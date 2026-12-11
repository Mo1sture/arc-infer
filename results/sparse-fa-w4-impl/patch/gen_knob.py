import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
src = open('ggml-sycl.cpp.orig').read()
hunks = [
    ("int g_ggml_sycl_debug_sparse_fa = 0;\n",
     "int g_ggml_sycl_debug_sparse_fa = 0;\nint g_ggml_sycl_sparse_fa_t = 0;  // W4: GGML_SYCL_SPARSE_FA_T multi-stream (ns>1) decode shape; default OFF (WI-4 adoption hold)\n"),
    ('        g_ggml_sycl_debug_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_DEBUG", 0);\n',
     '        g_ggml_sycl_debug_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_DEBUG", 0);\n        g_ggml_sycl_sparse_fa_t = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_T", 0);\n'),
    ('        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_DEBUG: %d\\n", g_ggml_sycl_debug_sparse_fa);\n',
     '        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_DEBUG: %d\\n", g_ggml_sycl_debug_sparse_fa);\n        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_T: %d\\n", g_ggml_sycl_sparse_fa_t);\n'),
]
out = src
for old, new in hunks:
    assert src.count(old) == 1, "hunk anchor not unique: %r count=%d" % (old[:50], src.count(old))
    out = out.replace(old, new)
open('ggml-sycl.cpp.new', 'w').write(out)
print("knob file written", len(out.splitlines()), "lines")