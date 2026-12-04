-- Load the library so _PG_init() installs the planner/executor hooks.
LOAD 'MODULE_PATHNAME';

CREATE FUNCTION yaap_jit_available()
RETURNS boolean
AS 'MODULE_PATHNAME', 'pg_yaap_jit_available'
LANGUAGE C STRICT;
