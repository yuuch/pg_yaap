#!/usr/bin/env python3
"""End-to-end Execution Trace & Cross-Platform Profiling tests against PostgreSQL."""
import argparse
import collections
import concurrent.futures
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = Path(os.environ.get('YAAP_LIBRARY', ROOT / 'build-release/pg_yaap.dylib')).resolve()
BASE = [PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1', '-P', 'pager=off']
OUT = Path(os.environ.get('YAAP_TEST_OUTPUT', ROOT / 'artifacts/execution-trace-tests')).resolve()
SCHEMA = f'yaap_trace_test_{os.getpid()}'


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def run(sql, timeout=120):
    return subprocess.run(BASE, input=sql, text=True, capture_output=True, timeout=timeout)


def checked(sql):
    result = run(sql)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout


def ddl(sql):
    triggers = checked("SET pg_yaap.enabled=off; SELECT evtname||':'||evtenabled::text "
                       "FROM pg_event_trigger WHERE evtname LIKE 'duckdb_%';")
    disable, restore = [], []
    for line in triggers.splitlines():
        name, state = line.rsplit(':', 1)
        qname = '"' + name.replace('"', '""') + '"'
        disable.append(f'ALTER EVENT TRIGGER {qname} DISABLE;')
        restore.append(f"ALTER EVENT TRIGGER {qname} " +
                       {'O': 'ENABLE', 'D': 'DISABLE', 'R': 'ENABLE REPLICA', 'A': 'ENABLE ALWAYS'}[state] + ';')
    checked('SET pg_yaap.enabled=off; BEGIN;' + ''.join(disable) + sql + ''.join(restore) + 'COMMIT;')


def setup(trace_dir='', workers=4, mode='basic', buffer_mb=1, application='',
          memory_limit='512MB', memory_soft_limit=None, leader_participation=False):
    parts = [
        f'LOAD {quote(LIBRARY)};',
        'SET pg_yaap.enabled=on;',
        f'SET pg_yaap.parallel_max_workers={workers};',
        f'SET pg_yaap.leader_participation={"on" if leader_participation else "off"};',
        f'SET pg_yaap.memory_limit={quote(memory_limit)};',
        "SET statement_timeout='90s';",
        f'SET pg_yaap.trace_mode={quote(mode)};',
        f'SET pg_yaap.trace_buffer_mb={buffer_mb};',
        f'SET pg_yaap.trace_output_dir={quote(trace_dir)};',
    ]
    if memory_soft_limit is not None:
        parts.append(f'SET pg_yaap.memory_soft_limit={quote(memory_soft_limit)};')
    if application:
        parts.append(f'SET application_name={quote(application)};')
    return ' '.join(parts) + ' '


def extract_trace_files(stderr):
    return [Path(m) for m in re.findall(r'pg_yaap\[trace\] file=(\S+)', stderr)]


def validate_perfetto_json(data, expect_complete=True, expected_mode=None):
    assert data.get('displayTimeUnit') == 'ms', data.get('displayTimeUnit')
    meta = data['yaap_trace']
    assert meta['format_version'] == 2, meta
    if expected_mode is not None:
        assert meta['trace_mode'] == expected_mode, (meta['trace_mode'], expected_mode)
    assert isinstance(meta['cpu_time_available'], bool), meta
    assert meta['execution_id'] > 0
    assert meta['leader_pid'] > 0
    assert meta['worker_count'] >= 1
    assert meta['buffer_capacity_per_process'] > 0
    assert meta['query_duration_ns'] >= 0
    assert meta['query_cpu_ns'] >= 0
    if expect_complete:
        assert meta['complete'] is True, meta
        assert meta['dropped_events'] == 0, meta
        assert meta['abnormal_processes'] == 0, meta

    # Validate processes & rusage summary.
    assert isinstance(meta.get('processes'), list) and len(meta['processes']) >= 1, meta
    for proc in meta['processes']:
        assert proc['role'] in ('leader', 'worker'), proc
        assert proc['os_pid'] > 0, proc
        rusage = proc['rusage']
        for key in ('user_ns', 'sys_ns', 'voluntary_ctxt_switches',
                    'involuntary_ctxt_switches', 'minor_page_faults', 'major_page_faults'):
            assert isinstance(rusage[key], int) and rusage[key] >= 0, (key, proc)

    # Validate per-pipeline exclusive wall-time sum invariant.
    assert isinstance(meta.get('pipelines'), list), meta
    for pipe in meta['pipelines']:
        wait_off_sum = sum(pipe['wait_off_cpu_by_kind_ns'].values())
        total_attributed = (
            pipe['compute_cpu_ns']
            + pipe['wait_cpu_ns']
            + wait_off_sum
            + pipe['unattributed_off_cpu_ns']
        )
        assert total_attributed == pipe['task_wall_ns'], (
            f"pipeline {pipe['pipeline_id']} wall invariant broken: {total_attributed} != {pipe['task_wall_ns']}",
            pipe,
        )
        assert pipe['compute_cpu_ns'] + pipe['wait_cpu_ns'] == pipe['task_cpu_ns'], pipe

    events = data['traceEvents']
    assert isinstance(events, list) and len(events) > 0

    meta_events = [e for e in events if e.get('ph') == 'M']
    non_meta = [e for e in events if e.get('ph') != 'M']
    assert any(e['name'] == 'process_name' and 'YAAP Leader' in e['args']['name'] for e in meta_events)
    assert any(e['name'] == 'process_name' and 'YAAP Pipeline Scheduler' in e['args']['name'] for e in meta_events)

    assert len(non_meta) == meta['total_events'], (len(non_meta), meta['total_events'])

    worker_starts = {}
    worker_exits = {}
    pipeline_ready = {}
    pipeline_finish = {}
    tasks = []
    waits = []
    for ev in non_meta:
        ph = ev['ph']
        assert ph in ('X', 'i'), ev
        assert isinstance(ev['ts'], (int, float)) and ev['ts'] >= 0, ev
        assert 'cat' in ev and 'pid' in ev and 'tid' in ev, ev
        args = ev.get('args', {})
        if ph == 'X':
            assert isinstance(ev['dur'], (int, float)) and ev['dur'] >= 0, ev
            if meta['cpu_time_available']:
                assert 'tts' in ev and 'tdur' in ev, ev
                assert ev['tdur'] >= 0 and ev['tdur'] <= ev['dur'] + 0.002, ev
                assert 'cpu_time_ns' in args and 'off_cpu_time_ns' in args, ev
                assert args['cpu_time_ns'] + args['off_cpu_time_ns'] == args['wall_time_ns'], ev
        else:
            assert ev.get('s') == 't', ev
        name = ev['name']
        if name == 'Worker Start':
            worker_starts[args['worker_id']] = ev['ts']
        elif name == 'Worker Exit':
            worker_exits[args['worker_id']] = ev['ts']
        elif name.endswith(' Ready') and name.startswith('Pipeline '):
            pipeline_ready[args['pipeline_id']] = ev['ts']
        elif name.endswith(' Finish') and name.startswith('Pipeline '):
            pipeline_finish[args['pipeline_id']] = ev['ts']
        elif name.startswith('Pipeline ') and ' / Task ' in name and ph == 'X':
            tasks.append(ev)
        elif name.startswith('Wait: ') and ph == 'X':
            waits.append(ev)

    if expected_mode == 'basic':
        assert len(waits) == 0, f'BASIC mode must not emit WAIT_EVENTs, got {waits[:3]}'

    if expect_complete:
        assert any(e['name'] == 'Query Execute' and e['ph'] == 'X' for e in non_meta)
        assert len(tasks) > 0
        for t in tasks:
            wid = t['args']['worker_id']
            assert wid in worker_starts, (wid, worker_starts)
            assert wid in worker_exits, (wid, worker_exits)
            assert worker_starts[wid] <= t['ts'] + 1.0, (worker_starts[wid], t)
            assert t['ts'] + t['dur'] <= worker_exits[wid] + 1.0, (t, worker_exits[wid])
            assert t['args']['outcome'] == 'ok', t
        for pid, r_ts in pipeline_ready.items():
            if pid in pipeline_finish:
                assert pipeline_finish[pid] >= r_ts, (pid, r_ts, pipeline_finish[pid])

    return meta, non_meta, tasks, waits


def run_case(name, query, trace_dir, workers=4, mode='basic', buffer_mb=1,
             memory_limit='512MB', memory_soft_limit=None, leader_participation=False):
    expected = checked('SET pg_yaap.enabled=off; ' + query)
    case_dir = trace_dir / name
    case_dir.mkdir(parents=True, exist_ok=True)
    res = run(setup(case_dir, workers=workers, mode=mode, buffer_mb=buffer_mb,
                    memory_limit=memory_limit, memory_soft_limit=memory_soft_limit,
                    leader_participation=leader_participation) + query)
    (OUT / f'{name}.stderr').write_text(res.stderr)
    assert res.returncode == 0, f'{name} failed: {res.stderr}'
    if ' ORDER BY ' in query:
        assert res.stdout == expected, f'{name}: result mismatch'
    else:
        assert sorted(res.stdout.splitlines()) == sorted(expected.splitlines()), f'{name}: result mismatch'
    files = extract_trace_files(res.stderr)
    if mode != 'off':
        assert len(files) == 1, f'{name}: expected 1 trace file, got {files}\n{res.stderr}'
        assert files[0].exists() and stat.S_IMODE(files[0].stat().st_mode) == 0o600
        data = json.loads(files[0].read_text())
        meta, non_meta, tasks, waits = validate_perfetto_json(
            data, expect_complete=True, expected_mode=mode)
        return files[0], data, meta, non_meta, tasks, waits
    else:
        assert len(files) == 0
        assert 'pg_yaap[trace]' not in res.stderr
        return None, None, None, None, None, None


def test_security_and_export_failures(scan_query):
    # 0. Old trace_enabled GUC removed; invalid trace_mode rejected
    old_guc = checked(f"LOAD {quote(LIBRARY)}; SELECT count(*) FROM pg_settings WHERE name = 'pg_yaap.trace_enabled';").strip()
    assert old_guc == '0', f'pg_yaap.trace_enabled should be removed, got count={old_guc}'

    bad_mode = run(f'LOAD {quote(LIBRARY)}; SET pg_yaap.trace_mode=system;')
    assert bad_mode.returncode != 0 and 'invalid value' in bad_mode.stderr, bad_mode.stderr

    # 1. Relative path rejected
    rel = run(setup('', mode='off') + "SET pg_yaap.trace_output_dir='relative/dir';")
    assert rel.returncode != 0 and 'absolute' in rel.stderr, rel.stderr

    # 2. Path traversal '..' rejected
    trav = run(setup('', mode='off') + "SET pg_yaap.trace_output_dir='/tmp/../etc';")
    assert trav.returncode != 0 and '..' in trav.stderr, trav.stderr

    # 3. Missing directory: SQL still succeeds with exact results, WARNING emitted
    expected = checked('SET pg_yaap.enabled=off; ' + scan_query)
    missing = run(setup(OUT / 'nonexistent_dir_xyz', workers=2, mode='basic') + scan_query)
    assert missing.returncode == 0 and missing.stdout == expected, missing.stderr
    assert 'could not create trace file' in missing.stderr, missing.stderr

    # 4. Empty trace_output_dir: SQL succeeds, NOTICE informs user
    empty_dir = run(setup('', workers=2, mode='basic') + scan_query)
    assert empty_dir.returncode == 0 and empty_dir.stdout == expected, empty_dir.stderr
    assert 'set pg_yaap.trace_output_dir' in empty_dir.stderr, empty_dir.stderr

    # 5. Unprivileged user cannot set trace_output_dir or write server files
    role = f'yaap_trace_unpriv_{os.getpid()}'
    ddl(f'CREATE ROLE {role}; GRANT USAGE ON SCHEMA {SCHEMA} TO {role}; '
        f'GRANT SELECT ON {SCHEMA}.a TO {role};')
    unpriv_dir = OUT / 'unpriv_export'
    unpriv_dir.mkdir(parents=True, exist_ok=True)
    try:
        denied = run(f'LOAD {quote(LIBRARY)}; SET ROLE {role}; '
                     f'SET pg_yaap.trace_output_dir={quote(unpriv_dir)};')
        assert denied.returncode != 0 and 'permission denied' in denied.stderr, denied.stderr

        no_write = run(setup(unpriv_dir, workers=1, mode='basic') + f'SET ROLE {role}; ' + scan_query)
        assert no_write.returncode == 0 and no_write.stdout == expected, no_write.stderr
        assert 'requires superuser or pg_write_server_files' in no_write.stderr, no_write.stderr
        assert not list(unpriv_dir.glob('*.json'))
    finally:
        ddl(f'REVOKE SELECT ON {SCHEMA}.a FROM {role}; '
            f'REVOKE USAGE ON SCHEMA {SCHEMA} FROM {role}; DROP ROLE {role};')


def test_concurrent_sessions(scan_query):
    conc_dir = OUT / f'concurrent_{time.time_ns()}'
    conc_dir.mkdir(parents=True, exist_ok=True)
    expected = checked('SET pg_yaap.enabled=off; ' + scan_query)

    def worker_fn(idx):
        mode = 'detail' if idx % 2 == 1 else 'basic'
        res = run(setup(conc_dir, workers=2, mode=mode) + scan_query)
        assert res.returncode == 0 and res.stdout == expected, (idx, res.stderr)
        files = extract_trace_files(res.stderr)
        assert len(files) == 1
        data = json.loads(files[0].read_text())
        validate_perfetto_json(data, expect_complete=True, expected_mode=mode)
        return files[0]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(worker_fn, range(4)))
    assert len(set(paths)) == 4, f'concurrent trace files collided: {paths}'


def test_abnormal_paths():
    heavy = (f'SELECT sum(a.id + b.id + c.id) FROM {SCHEMA}.a a '
             f'JOIN {SCHEMA}.b b ON a.k = b.k '
             f'JOIN {SCHEMA}.b c ON b.k = c.k;')
    for kind in ('cancel', 'worker_terminate'):
        app = f'yaap_trace_{kind}_{os.getpid()}'
        ab_dir = OUT / f'{kind}_{time.time_ns()}'
        ab_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(BASE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        proc.stdin.write(setup(ab_dir, workers=4, mode='detail', application=app) + heavy)
        proc.stdin.close()
        proc.stdin = None
        target = None
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and proc.poll() is None:
            backend = checked(f"SELECT pid FROM pg_stat_activity "
                              f"WHERE application_name={quote(app)} AND state='active';").strip()
            if backend:
                workers = checked(
                    "SELECT pid FROM pg_stat_activity "
                    f"WHERE backend_type = 'parallel worker' AND leader_pid = {int(backend)} "
                    "AND xact_start IS NOT NULL "
                    "AND wait_event IS DISTINCT FROM 'pg_yaap pool idle';"
                ).split()
                if workers:
                    target = backend if kind == 'cancel' else workers[0]
                    break
            time.sleep(0.02)
        try:
            assert target, f'{kind}: query finished before injection'
            fn = 'pg_cancel_backend' if kind == 'cancel' else 'pg_terminate_backend'
            checked(f'SELECT {fn}({int(target)});')
            stdout, stderr = proc.communicate(timeout=30)
            (OUT / f'{kind}.stderr').write_text(stderr)
            assert proc.returncode != 0, stdout
            files = extract_trace_files(stderr)
            assert len(files) == 1, f'{kind}: expected partial trace file\n{stderr}'
            data = json.loads(files[0].read_text())
            meta, _, _, _ = validate_perfetto_json(data, expect_complete=False, expected_mode='detail')
            assert meta['complete'] is False, meta
            reuse = run(setup('', workers=2, mode='off') + f'SELECT sum(id) FROM {SCHEMA}.a;')
            assert reuse.returncode == 0, reuse.stderr
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()


def test_overhead_comparison(query):
    perf_dir = OUT / f'perf_{time.time_ns()}'
    perf_dir.mkdir(parents=True, exist_ok=True)
    run(setup('', workers=4, mode='off') + query)
    iters = 5
    timings = {'off': [], 'basic': [], 'detail': []}
    for _ in range(iters):
        for mode in ('off', 'basic', 'detail'):
            t0 = time.monotonic()
            r = run(setup(perf_dir if mode != 'off' else '', workers=4, mode=mode) + query)
            timings[mode].append((time.monotonic() - t0) * 1000.0)
            assert r.returncode == 0, (mode, r.stderr)
    return {
        f'{m}_median_ms': round(sorted(vals)[iters // 2], 2)
        for m, vals in timings.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--abnormal', action='store_true',
                        help='also run query cancellation and worker termination tests')
    parser.add_argument('--tpch', action='store_true',
                        help='also validate representative TPC-H queries if lineitem exists')
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    trace_root = OUT / f'run_{time.time_ns()}'
    trace_root.mkdir(parents=True, exist_ok=True)

    ddl(f'CREATE SCHEMA {SCHEMA}; '
        f'CREATE TABLE {SCHEMA}.a(id bigint NOT NULL, k int NOT NULL); '
        f'INSERT INTO {SCHEMA}.a SELECT i, i % 97 FROM generate_series(1, 200000) i; '
        f'CREATE TABLE {SCHEMA}.b AS SELECT * FROM {SCHEMA}.a WHERE id % 3 = 0; '
        f'ANALYZE {SCHEMA}.a; ANALYZE {SCHEMA}.b;')

    scan = f'SELECT sum(id), count(*) FROM {SCHEMA}.a;'
    dep_join = (f'SELECT a.k, sum(a.id + b.id), count(*) FROM {SCHEMA}.a a '
                f'JOIN {SCHEMA}.b b ON a.id = b.id GROUP BY a.k ORDER BY a.k;')
    fan_in = (f'SELECT l.k, l.v, r.v FROM '
              f'(SELECT k, sum(id) v FROM {SCHEMA}.a GROUP BY k) l JOIN '
              f'(SELECT k, sum(id) v FROM {SCHEMA}.a WHERE id > 10 GROUP BY k) r '
              'ON l.k = r.k ORDER BY l.k;')
    spill_agg = (f'SELECT id % 100000 AS g, count(*), sum(id), min(k), max(k) '
                 f'FROM {SCHEMA}.a GROUP BY id % 100000 ORDER BY g LIMIT 20;')

    results = []
    try:
        # 1. Trace disabled (mode=off)
        run_case('trace_off', scan, trace_root, workers=4, mode='off')
        results.append({'case': 'trace_off', 'pass': True})

        # 2. Single worker (basic)
        _, _, meta, _, tasks, _ = run_case('single_worker', scan, trace_root, workers=1, mode='basic')
        assert meta['worker_count'] == 1
        assert all(t['args']['worker_id'] == 0 for t in tasks)
        results.append({'case': 'single_worker', 'pass': True, 'events': meta['total_events']})

        # 3. Multi worker (basic)
        _, _, meta, non_meta, tasks, _ = run_case('multi_worker', scan, trace_root, workers=4, mode='basic')
        assert meta['worker_count'] == 4
        run_tasks = [t for t in tasks if t['args']['task_kind'] == 'RUN']
        assert max(collections.Counter(t['args']['pipeline_id'] for t in run_tasks).values()) == 4
        results.append({'case': 'multi_worker', 'pass': True, 'events': meta['total_events']})

        # 4. Multi-pipeline with dependencies (basic)
        sample_file, _, meta, non_meta, tasks, _ = run_case(
            'multi_pipeline_deps', dep_join, trace_root, workers=4, mode='basic')
        assert len(meta['pipelines']) >= 3
        assert any(e['name'] == 'Worker Idle' for e in non_meta)
        assert any(e['name'].startswith('Event ') and 'Schedule' in e['name'] for e in non_meta)
        assert any(e['name'].startswith('Event ') and 'Finish' in e['name'] for e in non_meta)
        results.append({'case': 'multi_pipeline_deps', 'pass': True,
                        'pipelines': len(meta['pipelines']), 'sample_file': str(sample_file)})

        # 5. DETAIL mode with multi-pipeline join + leader_participation=on
        detail_file, detail_data, meta, non_meta, tasks, waits = run_case(
            'detail_leader_participates', dep_join, trace_root,
            workers=2, mode='detail', leader_participation=True)
        meta_events = [e for e in detail_data['traceEvents'] if e.get('ph') == 'M']
        assert any(e['name'] == 'process_name' and 'YAAP Leader + Worker' in e['args']['name']
                   for e in meta_events), meta_events
        results.append({'case': 'detail_leader_participates', 'pass': True,
                        'events': meta['total_events'], 'waits': len(waits),
                        'file': str(detail_file)})

        # 6. DETAIL mode under memory pressure (spill/eviction instrumentation)
        _, _, meta, _, _, waits = run_case(
            'detail_spill', spill_agg, trace_root,
            workers=2, mode='detail', memory_limit='256MB', memory_soft_limit='1MB')
        wait_kinds = collections.Counter(w['args']['wait_kind'] for w in waits)
        results.append({'case': 'detail_spill', 'pass': True,
                        'events': meta['total_events'], 'wait_kinds': dict(wait_kinds)})

        # 7. Fan-in multi-branch pipelines (detail)
        _, _, meta, _, _, _ = run_case('fan_in', fan_in, trace_root, workers=4, mode='detail')
        assert len(meta['pipelines']) >= 4
        results.append({'case': 'fan_in', 'pass': True, 'pipelines': len(meta['pipelines'])})

        # 8. Larger trace_buffer_mb setting (e.g. 8MB)
        _, _, meta, _, _, _ = run_case('buffer_8mb', scan, trace_root, workers=2, mode='basic', buffer_mb=8)
        assert meta['buffer_capacity_per_process'] >= 130000
        results.append({'case': 'buffer_8mb', 'pass': True,
                        'capacity': meta['buffer_capacity_per_process']})

        # 9. Security, permissions, and export failure resilience
        test_security_and_export_failures(scan)
        results.append({'case': 'security_and_export_failures', 'pass': True})

        # 10. Concurrent sessions (mixed basic & detail)
        test_concurrent_sessions(scan)
        results.append({'case': 'concurrent_sessions', 'pass': True})

        # 11. Abnormal paths (query cancel + worker termination in detail mode)
        if args.abnormal:
            test_abnormal_paths()
            results.append({'case': 'abnormal_cancel_and_worker_terminate', 'pass': True})

        # 12. 3-way overhead comparison (off vs basic vs detail)
        perf = test_overhead_comparison(dep_join)
        results.append({'case': 'overhead_comparison', 'pass': True, **perf})

        # 13. Optional TPC-H validation
        if args.tpch:
            has_lineitem = checked(
                "SET pg_yaap.enabled=off; SELECT to_regclass('public.lineitem') IS NOT NULL;").strip()
            if has_lineitem == 't':
                tpch_queries = {
                    'tpch_q6': (
                        "SELECT sum(l_extendedprice * l_discount) AS revenue "
                        "FROM lineitem "
                        "WHERE l_shipdate >= date '1994-01-01' "
                        "  AND l_shipdate < date '1994-01-01' + interval '1' year "
                        "  AND l_discount BETWEEN 0.05 AND 0.07 "
                        "  AND l_quantity < 24;"
                    ),
                    'tpch_q1': (
                        "SELECT l_returnflag, l_linestatus, sum(l_quantity), "
                        "sum(l_extendedprice), count(*) "
                        "FROM lineitem WHERE l_shipdate <= date '1998-09-02' "
                        "GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus;"
                    ),
                }
                for qname, qsql in tpch_queries.items():
                    tfile, _, tmeta, _, ttasks, twaits = run_case(
                        qname, qsql, trace_root, workers=4, mode='detail')
                    results.append({'case': qname, 'pass': True,
                                    'events': tmeta['total_events'],
                                    'tasks': len(ttasks),
                                    'waits': len(twaits),
                                    'file': str(tfile)})
    finally:
        ddl(f'DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;')
        (OUT / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')

    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
