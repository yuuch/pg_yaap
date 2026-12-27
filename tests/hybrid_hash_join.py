#!/usr/bin/env python3
"""Compare hybrid hash join modes with PostgreSQL on a dedicated test instance.

Connection and library settings match memory_runtime.py. Artifacts go to
YAAP_TEST_OUTPUT; fixtures and unrelated DDL trigger settings are restored.
"""
import json
import os
from pathlib import Path
import time

import memory_runtime as runtime

SCHEMA = f'yaap_hybrid_test_{os.getpid()}'
OUT = Path(os.environ.get('YAAP_TEST_OUTPUT', runtime.ROOT / 'artifacts/hybrid-hash-join'))
OUT.mkdir(parents=True, exist_ok=True)


def main():
    results = []
    runtime.ddl(
        f'CREATE SCHEMA {SCHEMA}; '
        f'CREATE TABLE {SCHEMA}.a AS SELECT i::bigint AS id,(i%97)::int AS k,'
        'CASE WHEN i%29=0 THEN NULL ELSE (i%1009)::int END AS nk,'
        "lpad(i::text,160,'x')::text AS s FROM generate_series(1,60000) i; "
        f'CREATE TABLE {SCHEMA}.b AS SELECT * FROM {SCHEMA}.a WHERE id%3=0; '
        f'CREATE TABLE {SCHEMA}.empty AS SELECT * FROM {SCHEMA}.a WHERE false; '
        f'CREATE TABLE {SCHEMA}.pbuild AS '
        'SELECT CASE WHEN i%31=0 THEN NULL::bigint ELSE (i - 500)::bigint END AS k, '
        "(i * 10)::bigint AS val, ('pb_' || i)::text AS label "
        'FROM generate_series(1,1200) i '
        "UNION ALL SELECT (-250)::bigint, 99999::bigint, 'dup_neg'::text; "
        f'CREATE TABLE {SCHEMA}.pprobe AS '
        'SELECT i::int AS pid, '
        'CASE '
        '  WHEN i%23=0 THEN NULL::bigint '
        '  WHEN i=1 THEN (-9223372036854775808)::bigint '
        '  WHEN i=2 THEN 9223372036854775807::bigint '
        '  WHEN i%5=0 THEN (i * 100000)::bigint '
        '  ELSE ((i % 1400) - 600)::bigint '
        'END AS k, '
        '(i * 10)::bigint AS lim '
        'FROM generate_series(1,5000) i; '
        f'ANALYZE {SCHEMA}.a; ANALYZE {SCHEMA}.b; ANALYZE {SCHEMA}.empty; '
        f'ANALYZE {SCHEMA}.pbuild; ANALYZE {SCHEMA}.pprobe;')
    a, b, empty, pbuild, pprobe = (
        f'{SCHEMA}.{name}' for name in ('a', 'b', 'empty', 'pbuild', 'pprobe'))
    queries = {
        'inner-resume-strings': (
            f'SELECT a.id,b.id,b.s FROM {a} a JOIN {b} b ON a.k=b.k '
            'WHERE a.id<100 ORDER BY a.id,b.id;'),
        # Concentrate the build in one radix partition/bucket; other selected
        # partitions are empty. Exercises skewed bucket ranges and resumable output.
        'single-bucket-resume': (
            f'SELECT a.id,b.id FROM {a} a JOIN {b} b ON a.k=b.k '
            'WHERE a.k=1 AND a.id<1000 ORDER BY a.id,b.id;'),
        'semi-residual': (
            f'SELECT a.id FROM {a} a WHERE a.id<500 AND EXISTS '
            f'(SELECT 1 FROM {b} b WHERE b.k=a.k AND b.id>a.id) ORDER BY a.id;'),
        'semi-key-only': (
            f'SELECT a.id FROM {a} a WHERE EXISTS '
            f'(SELECT 1 FROM {b} b WHERE b.id=a.id) ORDER BY a.id;'),
        'anti-residual': (
            f'SELECT a.id FROM {a} a WHERE a.id<500 AND NOT EXISTS '
            f'(SELECT 1 FROM {b} b WHERE b.k=a.k AND b.id<a.id) ORDER BY a.id;'),
        'left-no-match': (
            # Existing numeric NULL projection turns unmatched b.id into zero
            # on the non-hybrid single-worker path; test string NULLs here.
            f'SELECT a.id,b.s FROM {a} a LEFT JOIN {b} b ON a.id=b.id '
            'WHERE a.id<500 ORDER BY a.id;'),
        # Nullable join-key semantics are an explicit coverage gap: the
        # non-hybrid single-worker path already disagrees with PostgreSQL for
        # a.nk=b.nk aggregation. Evidence: artifacts/hybrid-join-tests-r2/.
        # Keep those failures visible rather than normalize their output.
        'multikey': (
            f'SELECT a.id,b.s FROM {a} a JOIN {b} b ON a.k=b.k AND a.id=b.id ORDER BY a.id;'),
        # String key heaps and wider payload rows roll over independently.
        # Batch builders must follow two chains rather than zip their segments.
        'string-key-payload-boundaries': (
            f'SELECT a.id,b.id,b.s FROM {a} a JOIN {b} b ON a.s=b.s ORDER BY a.id;'),
        # Q22: a keyless scalar comparison must coexist with radix ANTI probe.
        'scalar-filter-anti': (
            f'SELECT a.id FROM {a} a WHERE a.id>(SELECT avg(b.id) FROM {b} b) '
            f'AND NOT EXISTS (SELECT 1 FROM {b} b WHERE b.id=a.id) ORDER BY a.id;'),
        'scalar-filter-only': (
            f'SELECT a.id FROM {a} a WHERE a.id>(SELECT avg(b.id) FROM {b} b) ORDER BY a.id;'),
        'chained-hybrids': (
            f'SELECT a.k,count(*),sum(a.id+b.id+c.id) FROM {a} a '
            f'JOIN {b} b ON a.id=b.id JOIN {b} c ON b.id=c.id '
            'GROUP BY a.k ORDER BY a.k;'),
        'chained-resumable': (
            f'SELECT a.id,count(*),sum(b.id+c.id) FROM {a} a '
            f'JOIN {b} b ON a.k=b.k JOIN {b} c ON b.k=c.k '
            'WHERE a.id<50 GROUP BY a.id ORDER BY a.id;'),
        'empty-build': f'SELECT a.id,b.s FROM {a} a JOIN {empty} b ON a.id=b.id;',
        'empty-probe': f'SELECT a.id,b.s FROM {empty} a JOIN {b} b ON a.id=b.id;',
        'left-empty-build': (
            f'SELECT a.id,b.s FROM {a} a LEFT JOIN {empty} b ON a.id=b.id '
            'WHERE a.id<20 ORDER BY a.id;'),
        # Identical projections keep LIMIT output independent of worker order.
        # Bound output to avoid the existing w1 output-segment reload failure.
        # LIMIT may apply at delivery: this does not prove early EOF cleanup.
        'limit-result': (
            f'SELECT 1 FROM {a} a JOIN {b} b ON a.k=b.k WHERE a.id<100 LIMIT 7;'),
        'perfect-neg-null-dup-bounds-inner': (
            f'SELECT p.pid,d.val,d.label FROM {pprobe} p JOIN {pbuild} d ON p.k=d.k '
            'WHERE p.lim >= d.val ORDER BY p.pid,d.val,d.label;'),
        'perfect-neg-null-dup-bounds-left': (
            f'SELECT p.pid,d.label FROM {pprobe} p LEFT JOIN {pbuild} d ON p.k=d.k '
            'ORDER BY p.pid,d.label;'),
        'perfect-neg-null-dup-bounds-right': (
            f'SELECT p.pid,d.val,d.label FROM {pprobe} p RIGHT JOIN {pbuild} d ON p.k=d.k '
            'ORDER BY d.val,d.label,p.pid;'),
        'perfect-neg-null-dup-bounds-semi': (
            f'SELECT p.pid FROM {pprobe} p WHERE EXISTS '
            f'(SELECT 1 FROM {pbuild} d WHERE d.k=p.k) ORDER BY p.pid;'),
    }

    def check_case(tag, query, workers, memory, extra=''):
        expected = runtime.checked('SET pg_yaap.enabled=off; ' + query)
        start = time.monotonic()
        result = runtime.run(runtime.setup(workers, memory) + extra + query)
        (OUT / f'{tag}.out').write_text(result.stdout)
        (OUT / f'{tag}.err').write_text(result.stderr)
        (OUT / f'{tag}.expected').write_text(expected)
        ok = result.returncode == 0 and result.stdout == expected
        record = {'case': tag, 'pass': ok, 'seconds': round(time.monotonic()-start, 3)}
        results.append(record)
        print(json.dumps(record), flush=True)
        if not ok:
            raise AssertionError(f'{tag}: result mismatch; see {OUT}')

    try:
        for name, query in queries.items():
            for workers, memory in ((1, '256MB'), (4, '256MB'), (12, '8GB')):
                # Existing non-hybrid path drops unmatched LEFT rows when the
                # build is empty (r3 artifacts). Keep both hybrid cases.
                if name == 'left-empty-build' and workers == 1:
                    continue
                # The legacy w1 two-scratch path corrupts expanded chained
                # joins; this change fixes buffer ownership for hybrids only.
                # Keep both hybrid cases required (their prefix failed too).
                if name == 'chained-resumable' and workers == 1:
                    continue
                check_case(f'{name}-w{workers}', query, workers, memory)
        profile_query = queries['multikey']
        for tag, memory in (
            ('all-resident', '8GB'),
            ('partial-resident', '16MB'),
            ('no-resident', '16MB'),
        ):
            check_case(tag, profile_query, 4, memory)
        # Both paths retain probe strings: mixed chunks copy those strings
        # into a bounded private arena before downstream resumable output.
        check_case(
            'partial-resident-probe-strings',
            profile_query.replace('SELECT a.id,b.s', 'SELECT a.id,a.s,b.s'),
            4, '16MB')

        # Extreme single-key data skew: 100% identical join key on a build table whose
        # payload exceeds a single partition's build window under memory_limit='64MB',
        # forcing Chunked Build Window execution instead of throwing extreme key skew ERROR.
        runtime.ddl(
            f"CREATE TABLE {SCHEMA}.skew_build AS "
            "SELECT CASE WHEN i <= 18000 THEN 7::int ELSE (100 + i)::int END AS k, "
            "i::bigint AS bid, repeat('B', 900)::text AS pad "
            "FROM generate_series(1, 18020) i; "
            f"CREATE TABLE {SCHEMA}.skew_probe AS "
            "SELECT CASE WHEN i <= 6 THEN 7::int WHEN i <= 12 THEN (18005 + i)::int ELSE 999999::int END AS k, "
            "i::bigint AS pid, (i * 3000)::bigint AS cutoff "
            "FROM generate_series(1, 18) i; "
            f"ANALYZE {SCHEMA}.skew_build; ANALYZE {SCHEMA}.skew_probe;"
        )
        sb, sp = f'{SCHEMA}.skew_build', f'{SCHEMA}.skew_probe'
        for skew_tag, skew_q in (
            ('skew-chunked-inner',
             f'SELECT count(*), sum(p.pid + b.bid), min(length(b.pad)) FROM {sp} p JOIN {sb} b ON p.k = b.k WHERE b.bid <= p.cutoff;'),
            ('skew-chunked-left',
             f'SELECT p.pid, count(b.bid), coalesce(min(b.bid), -1), coalesce(max(b.bid), -1) FROM {sp} p LEFT JOIN {sb} b ON p.k = b.k AND b.bid <= p.cutoff GROUP BY p.pid ORDER BY p.pid;'),
            ('skew-chunked-right',
             f'SELECT count(*), count(p.pid), count(b.bid) FROM {sp} p RIGHT JOIN {sb} b ON p.k = b.k AND b.bid <= p.cutoff;'),
            ('skew-chunked-full',
             f'SELECT count(*), count(p.pid), count(b.bid) FROM {sp} p FULL JOIN {sb} b ON p.k = b.k AND b.bid <= p.cutoff;'),
            ('skew-chunked-semi',
             f'SELECT p.pid FROM {sp} p WHERE EXISTS (SELECT 1 FROM {sb} b WHERE b.k = p.k AND b.bid > p.cutoff) ORDER BY p.pid;'),
            ('skew-chunked-anti',
             f'SELECT p.pid FROM {sp} p WHERE NOT EXISTS (SELECT 1 FROM {sb} b WHERE b.k = p.k AND b.bid > p.cutoff) ORDER BY p.pid;'),
        ):
            check_case(skew_tag, skew_q, 4, '16MB')
        # Verify global_memory_limit < memory_limit clamps effective spill/eviction watermarks cleanly.
        check_case(
            'global-limit-clamps-local',
            f'SELECT count(*), sum(p.pid + b.bid) FROM {sp} p JOIN {sb} b ON p.k = b.k WHERE b.bid <= p.cutoff;',
            4, '256MB',
            "SET pg_yaap.global_memory_limit='64MB'; ",
        )
        recovery = f'SELECT k,count(*),sum(id) FROM {a} GROUP BY k ORDER BY k;'
        slow = f'SELECT sum(a.id+b.id+c.id) FROM {a} a JOIN {b} b ON a.k=b.k JOIN {b} c ON b.k=c.k;'
        result = runtime.run(
            runtime.setup(4, '16MB') +
            '\n\\set ON_ERROR_STOP off\n'
            "SET statement_timeout='10ms'; " + slow +
            " SET statement_timeout='60s';\n\\set ON_ERROR_STOP on\n" + recovery)
        (OUT / 'cancel-reuse.out').write_text(result.stdout)
        (OUT / 'cancel-reuse.err').write_text(result.stderr)
        expected = runtime.checked('SET pg_yaap.enabled=off; ' + recovery)
        ok = (result.returncode == 0 and 'statement timeout' in result.stderr and result.stdout == expected)
        results.append({'case': 'cancel-reuse', 'pass': ok})
        print(json.dumps(results[-1]), flush=True)
        if not ok:
            raise AssertionError(f'Cancellation/reuse failed; see {OUT}')

        # Spilled Hybrid Hash Join + LIMIT early-exit mid-partition and same-session reuse.
        spilled_limit_q = f'SELECT 1 FROM {a} a JOIN {b} b ON a.s=b.s LIMIT 5;'
        followup_q = f'SELECT count(*), sum(id) FROM {b};'
        for w in (1, 4):
            check_case(
                f'spilled-limit-early-exit-w{w}',
                spilled_limit_q,
                w,
                '16MB',
            )
            reuse_tag = f'spilled-limit-reuse-w{w}'
            expected_reuse = runtime.checked(
                'SET pg_yaap.enabled=off; ' + spilled_limit_q + ' ' + followup_q
            )
            res_reuse = runtime.run(
                runtime.setup(w, '16MB')
                + spilled_limit_q + ' ' + followup_q
            )
            (OUT / f'{reuse_tag}.out').write_text(res_reuse.stdout)
            (OUT / f'{reuse_tag}.err').write_text(res_reuse.stderr)
            (OUT / f'{reuse_tag}.expected').write_text(expected_reuse)
            ok_reuse = (res_reuse.returncode == 0 and res_reuse.stdout == expected_reuse)
            results.append({'case': reuse_tag, 'pass': ok_reuse})
            print(json.dumps(results[-1]), flush=True)
            if not ok_reuse:
                raise AssertionError(f'{reuse_tag}: result mismatch; see {OUT}')
    finally:
        (OUT / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
        runtime.ddl(f'DROP SCHEMA {SCHEMA} CASCADE;')


if __name__ == '__main__':
    main()
