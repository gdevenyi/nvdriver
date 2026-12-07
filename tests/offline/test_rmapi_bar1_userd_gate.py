"""Compile and execute the production C BAR1 dedicated-USERD gate from rmapi_node.c."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RMAPI_NODE_C = ROOT / "kernel-open" / "nvidia" / "rmapi_node.c"


def extract_dedicated_userd_snippets(source: str):
    """Extract the production `pascal_userd_gpu` arch classifier and
    `nv_rs_rmapi_is_dedicated_userd_runtime_locked` body verbatim from `rmapi_node.c`.
    """
    fn_match = re.search(
        r"static bool nv_rs_rmapi_is_dedicated_userd_runtime_locked\("
        r"[^)]*\)\s*\{[^}]*\}",
        source,
        re.DOTALL,
    )
    if not fn_match:
        raise AssertionError("nv_rs_rmapi_is_dedicated_userd_runtime_locked not found")

    arch_match = re.search(
        r"u32 boot_arch = \(desc->boot0 >> 20\) & 0x1ff;\s*"
        r"node->pascal_userd_gpu = [^;]+;",
        source,
        re.DOTALL,
    )
    if not arch_match:
        raise AssertionError("pascal_userd_gpu boot_arch classifier not found")

    return fn_match.group(0), arch_match.group(0)


@unittest.skipUnless(shutil.which("cc"), "requires a host C compiler")
class RmapiBar1UserdGateTests(unittest.TestCase):
    def test_c_gate_denies_dedicated_userd_with_runtime_engines_and_allows_gv100(self):
        source = RMAPI_NODE_C.read_text()
        gate_fn, arch_stmt = extract_dedicated_userd_snippets(source)

        # Also verify both BAR1 entry points (`nv_rs_rmapi_gpu_pci_get_bar1_identity` and
        # `nv_rs_rmapi_kernel_open_gpu`) delegate to the exact same C gate helper.
        self.assertGreaterEqual(
            source.count("nv_rs_rmapi_is_dedicated_userd_runtime_locked("),
            3,  # 1 definition + 2 production call sites
        )

        harness = f"""
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

typedef uint32_t u32;

struct nv_rs_rmapi_gpu_desc {{
    u32 boot0;
}};

struct nv_rs_rmapi_gpu_node {{
    bool pascal_userd_gpu;
    bool userd_runtime_live;
}};

static bool g_runtime_engines = false;
static bool nv_rs_runtime_engines(void) {{
    return g_runtime_engines;
}}

{gate_fn}

static void init_node(struct nv_rs_rmapi_gpu_node *node, u32 boot0, bool userd_live) {{
    struct nv_rs_rmapi_gpu_desc desc_val = {{ .boot0 = boot0 }};
    struct nv_rs_rmapi_gpu_desc *desc = &desc_val;
    {arch_stmt}
    node->userd_runtime_live = userd_live;
}}

int main(void) {{
    const u32 dedicated_boot0s[] = {{
        0x117000a2u, /* GM107 */
        0x118000a2u, /* GM108 */
        0x120000a1u, /* GM200 */
        0x124000a1u, /* GM204 */
        0x126000a1u, /* GM206 */
        0x130000a1u, /* GP100 */
        0x134000a1u, /* GP104 */
    }};
    const u32 allowed_boot0s[] = {{
        0x140000a1u, /* GV100 control */
        0x176000a1u, /* GA106 control */
    }};
    struct nv_rs_rmapi_gpu_node node;
    size_t i;

    /* Dedicated-USERD GPUs: denied when runtime_engines=1 even before USERD is live. */
    for (i = 0; i < sizeof(dedicated_boot0s) / sizeof(dedicated_boot0s[0]); i++) {{
        g_runtime_engines = true;
        init_node(&node, dedicated_boot0s[i], false);
        assert(node.pascal_userd_gpu);
        assert(nv_rs_rmapi_is_dedicated_userd_runtime_locked(&node) == true);

        /* Also denied when USERD is already live regardless of module parameter. */
        g_runtime_engines = false;
        init_node(&node, dedicated_boot0s[i], true);
        assert(nv_rs_rmapi_is_dedicated_userd_runtime_locked(&node) == true);

        /* Allowed only when neither runtime_engines nor userd_runtime_live is active. */
        g_runtime_engines = false;
        init_node(&node, dedicated_boot0s[i], false);
        assert(nv_rs_rmapi_is_dedicated_userd_runtime_locked(&node) == false);
    }}

    /* Control GPUs (GV100, GA106): always allowed by the dedicated-USERD BAR1 gate. */
    for (i = 0; i < sizeof(allowed_boot0s) / sizeof(allowed_boot0s[0]); i++) {{
        g_runtime_engines = true;
        init_node(&node, allowed_boot0s[i], false);
        assert(!node.pascal_userd_gpu);
        assert(nv_rs_rmapi_is_dedicated_userd_runtime_locked(&node) == false);

        g_runtime_engines = true;
        init_node(&node, allowed_boot0s[i], true);
        assert(nv_rs_rmapi_is_dedicated_userd_runtime_locked(&node) == false);
    }}

    puts("ok");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "gate_test.c"
            bin_path = Path(td) / "gate_test"
            src_path.write_text(harness)
            build = subprocess.run(
                [shutil.which("cc"), "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=15)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(run.stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()
