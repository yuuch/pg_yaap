#!/usr/bin/env python3
"""Exercise real extended-protocol portal Execute row limits with YAAP."""
import os
from pathlib import Path
import socket
import struct
import subprocess

PSQL = os.environ.get('PSQL', 'psql')
LIBRARY = str(Path(os.environ['YAAP_LIBRARY']).resolve()).replace("'", "''")
SCHEMA = f'yaap_bounded_portal_{os.getpid()}'


def psql(sql):
    return subprocess.run([PSQL, '-X', '-qAt', '-v', 'ON_ERROR_STOP=1'], input=sql,
                          text=True, capture_output=True, check=True, timeout=30).stdout


class Connection:
    def __init__(self):
        host = os.environ.get('PGHOST', '/tmp')
        port = int(os.environ.get('PGPORT', '5432'))
        if host.startswith('/'):
            self.sock = socket.socket(socket.AF_UNIX)
            self.sock.connect(f'{host}/.s.PGSQL.{port}')
        else:
            self.sock = socket.create_connection((host, port), timeout=30)
        self.sock.settimeout(30)
        user = os.environ.get('PGUSER', os.environ.get('USER', 'postgres'))
        database = os.environ.get('PGDATABASE', user)
        payload = b'user\0' + user.encode() + b'\0database\0' + database.encode() + b'\0\0'
        self.sock.sendall(struct.pack('!II', len(payload) + 8, 196608) + payload)
        self.until_ready()

    def read_exact(self, n):
        data = b''
        while len(data) < n:
            part = self.sock.recv(n - len(data))
            if not part:
                raise RuntimeError('PostgreSQL disconnected')
            data += part
        return data

    def send(self, kind, payload=b''):
        self.sock.sendall(kind + struct.pack('!I', len(payload) + 4) + payload)

    def until_ready(self):
        messages = []
        while True:
            kind = self.read_exact(1)
            length = struct.unpack('!I', self.read_exact(4))[0] - 4
            payload = self.read_exact(length)
            if kind == b'E':
                raise AssertionError(f'PostgreSQL error: {payload!r}')
            if kind == b'R' and payload[:4] != b'\0\0\0\0':
                raise RuntimeError('bounded portal test requires trust authentication')
            messages.append((kind, payload))
            if kind == b'Z':
                return messages

    def query(self, query):
        self.send(b'Q', query.encode() + b'\0')
        return self.until_ready()

    def bind(self, query):
        self.send(b'P', b's\0' + query.encode() + b'\0' + struct.pack('!H', 0))
        self.send(b'B', b'p\0s\0' + struct.pack('!HHH', 0, 0, 0))
        self.send(b'S')
        self.until_ready()

    def execute(self, count):
        self.send(b'E', b'p\0' + struct.pack('!I', count))
        self.send(b'S')
        messages = self.until_ready()
        rows = [int(payload[6:].decode()) for kind, payload in messages if kind == b'D']
        return rows, [kind for kind, _ in messages]


def main():
    psql(f'CREATE SCHEMA {SCHEMA}; CREATE TABLE {SCHEMA}.items AS '
         'SELECT generate_series(1,30)::int AS i;')
    try:
        plan = psql(f"LOAD '{LIBRARY}'; EXPLAIN (COSTS OFF) SELECT i FROM {SCHEMA}.items ORDER BY i;")
        if 'YAAP optimizer' not in plan:
            raise AssertionError(f'query did not use YAAP: {plan}')
        conn = Connection()
        try:
            conn.query(f"LOAD '{LIBRARY}'; SET pg_yaap.parallel_max_workers=2; BEGIN")
            conn.bind(f'SELECT i FROM {SCHEMA}.items ORDER BY i')
            first, a = conn.execute(7)
            second, b = conn.execute(7)
            rest, c = conn.execute(0)
            if first + second + rest != list(range(1,31)) or list(map(len, (first, second, rest))) != [7, 7, 16]:
                raise AssertionError(f'wrong portal chunks: {first}, {second}, {rest}')
            if b's' not in a or b's' not in b or b'C' not in c:
                raise AssertionError(f'portal state incorrect: {a}, {b}, {c}')
            conn.query('ROLLBACK')
        finally:
            conn.sock.close()
        # Exact batch boundaries suspend first; the next Execute discovers EOF.
        # Once complete, repeated Execute calls remain empty. Compare with PG.
        for enabled in ('off', 'on'):
            for predicate, expected in (('', list(range(1, 31))), (' WHERE i < 0', [])):
                boundary = Connection()
                try:
                    boundary.query(f"LOAD '{LIBRARY}'; SET pg_yaap.enabled={enabled}; BEGIN")
                    boundary.bind(f'SELECT i FROM {SCHEMA}.items{predicate} ORDER BY i')
                    rows, kinds = boundary.execute(30)
                    if rows != expected or (b's' if expected else b'C') not in kinds:
                        raise AssertionError(f'bad boundary fetch {enabled}: {rows}, {kinds}')
                    for _ in range(2):
                        rows, kinds = boundary.execute(30)
                        if rows or b'C' not in kinds:
                            raise AssertionError(f'bad EOF fetch {enabled}: {rows}, {kinds}')
                    boundary.query('ROLLBACK')
                finally:
                    boundary.sock.close()
        # PL/pgSQL cursor execution has its own internal fetch size.
        psql(f"LOAD '{LIBRARY}'; SET pg_yaap.routing_mode='force'; DO $$ DECLARE r record; n int := 0; BEGIN "
             f"FOR r IN SELECT i FROM {SCHEMA}.items LOOP n := n + 1; END LOOP; "
             "IF n <> 30 THEN RAISE EXCEPTION 'bad row count %', n; END IF; END $$;")
        fetched = psql(f"LOAD '{LIBRARY}';\n\\set FETCH_COUNT 7\n"
                       f"SELECT i FROM {SCHEMA}.items ORDER BY i;\n")
        if [int(row) for row in fetched.splitlines()] != list(range(1, 31)):
            raise AssertionError(f'psql FETCH_COUNT returned incorrect rows: {fetched!r}')
        print('PASS: YAAP extended portal partial fetch and PL/pgSQL iteration')
    finally:
        psql(f'DROP SCHEMA {SCHEMA} CASCADE;')


if __name__ == '__main__':
    main()
