/*
 * Whole-archive standalone link verification entry point.
 *
 * Linked with Meson `link_whole` against `libyaap_core.a`, `libyaap_optimizer.a`,
 * `libyaap_executor_compiler.a`, `libyaap_executor_storage.a`,
 * `libyaap_executor_operators.a`, and `libyaap_executor_runtime.a` with ZERO
 * PostgreSQL libraries or `-bundle_loader postgres` flags. Forces the system
 * linker to resolve every object file in the standalone engine tiers purely
 * against standard C/C++ runtime libraries, making hidden `extern "C"` forward
 * declarations of PostgreSQL backend symbols a hard link-time error.
 */
int
main()
{
	return 0;
}
