"""Compile and execute the production C BAR1 dedicated-USERD gate and both callers from rmapi_node.c."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RMAPI_NODE_C = ROOT / "kernel-open" / "nvidia" / "rmapi_node.c"


def extract_c_function(source: str, signature_prefix: str) -> str:
    """Extract a complete C function definition starting with `signature_prefix` using balanced braces."""
    start = source.find(signature_prefix)
    if start < 0:
        raise AssertionError(f"function {signature_prefix!r} not found in {RMAPI_NODE_C}")
    # Skip any forward declaration ending in `;` before the real definition.
    while True:
        brace = source.find("{", start)
        semi = source.find(";", start)
        if brace < 0:
            raise AssertionError(f"opening brace for {signature_prefix!r} not found")
        if semi != -1 and semi < brace:
            start = source.find(signature_prefix, semi + 1)
            if start < 0:
                raise AssertionError(f"definition for {signature_prefix!r} not found")
            continue
        break
    depth = 0
    in_str = False
    in_char = False
    in_line_comment = False
    in_block_comment = False
    i = brace
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_str:
            if ch == "\\":
                i += 1
            elif ch == '"':
                in_str = False
        elif in_char:
            if ch == "\\":
                i += 1
            elif ch == "'":
                in_char = False
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch == '"':
                in_str = True
            elif ch == "'":
                in_char = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[start : i + 1]
        i += 1
    raise AssertionError(f"unterminated function body for {signature_prefix!r}")


def extract_dedicated_userd_snippets(source: str):
    """Extract the production `pascal_userd_gpu` arch classifier, gate helper, and both
    production BAR1 callers (`nv_rs_rmapi_gpu_pci_get_bar1_identity` and
    `nv_rs_rmapi_kernel_open_gpu`) verbatim from `rmapi_node.c`.
    """
    gate_fn = extract_c_function(
        source, "static bool nv_rs_rmapi_is_dedicated_userd_runtime_locked("
    )
    identity_fn = extract_c_function(
        source, "static struct pci_dev *nv_rs_rmapi_gpu_pci_get_bar1_identity("
    )
    kernel_open_fn = extract_c_function(source, "int nv_rs_rmapi_kernel_open_gpu(")

    arch_match = re.search(
        r"u32 boot_arch = \(desc->boot0 >> 20\) & 0x1ff;\s*"
        r"node->pascal_userd_gpu = [^;]+;",
        source,
        re.DOTALL,
    )
    if not arch_match:
        raise AssertionError("pascal_userd_gpu boot_arch classifier not found")

    return gate_fn, identity_fn, kernel_open_fn, arch_match.group(0)


@unittest.skipUnless(shutil.which("cc"), "requires a host C compiler")
class RmapiBar1UserdGateTests(unittest.TestCase):
    def test_c_gate_and_both_callers_enforce_dedicated_userd_denial(self):
        source = RMAPI_NODE_C.read_text()
        gate_fn, identity_fn, kernel_open_fn, arch_stmt = extract_dedicated_userd_snippets(source)

        harness = f"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef struct {{ int val; }} atomic_t;

#define NV_RS_RMAPI_MAX_GPUS 4

struct pci_dev {{ int dummy; }};
struct nv_rs_gpu_owner {{ int dummy; }};
struct nv_rs_rmapi_gpu_desc {{
    u32 boot0;
}};

struct nv_rs_rmapi_gpu_node {{
    bool live;
    u32 gpu_id;
    struct pci_dev *pdev;
    struct nv_rs_gpu_owner *owner;
    atomic_t runtime_start_users;
    bool pascal_userd_gpu;
    bool userd_runtime_live;
}};

static int nv_rs_rmapi_lock = 0;
static int nv_rs_rmapi_gpu_dev_lock = 0;
static int nv_rs_rmapi_owner_wq = 0;
static int g_dummy_state = 1;
static void *nv_rs_rmapi_state = &g_dummy_state;
static struct nv_rs_rmapi_gpu_node nv_rs_rmapi_gpu_nodes[NV_RS_RMAPI_MAX_GPUS];

static int g_mutex_depth = 0;
static int g_spin_depth = 0;
static int g_pci_dev_get_calls = 0;
static int g_runtime_start_calls = 0;
static int g_gpu_open_calls = 0;
static int g_read_attach_calls = 0;
static int g_pr_info_calls = 0;

static void mutex_lock(int *m) {{ (void)m; g_mutex_depth++; }}
static void mutex_unlock(int *m) {{ (void)m; assert(g_mutex_depth > 0); g_mutex_depth--; }}
#define spin_lock_irqsave(lock, flags) do {{ (void)(lock); (flags) = 0; g_spin_depth++; }} while (0)
#define spin_unlock_irqrestore(lock, flags) do {{ (void)(lock); (void)(flags); assert(g_spin_depth > 0); g_spin_depth--; }} while (0)
#define pr_info_ratelimited(fmt, ...) do {{ (void)(fmt); g_pr_info_calls++; }} while (0)

static struct pci_dev *pci_dev_get(struct pci_dev *dev) {{
    g_pci_dev_get_calls++;
    return dev;
}}
static void atomic_inc(atomic_t *v) {{ v->val++; }}
static bool atomic_dec_and_test(atomic_t *v) {{ v->val--; return v->val == 0; }}
static void wake_up_all(int *wq) {{ (void)wq; }}

static int nv_rs_rmapi_gpu_minor(void *state, u32 domain, u8 bus, u8 slot) {{
    u32 target = ((domain & 0xffffu) << 16) | ((u32)bus << 8) | (u32)slot;
    int i;
    (void)state;
    for (i = 0; i < NV_RS_RMAPI_MAX_GPUS; i++) {{
        if (nv_rs_rmapi_gpu_nodes[i].live && nv_rs_rmapi_gpu_nodes[i].gpu_id == target)
            return i;
    }}
    return -ENODEV;
}}

static int nv_rs_gpu_owner_runtime_start(struct nv_rs_gpu_owner *owner) {{
    (void)owner;
    g_runtime_start_calls++;
    return 0;
}}

static int nv_rs_rmapi_gpu_open(void *state, u32 minor) {{
    (void)state;
    (void)minor;
    g_gpu_open_calls++;
    return 0;
}}

static void nv_rs_rmapi_read_attach_registers(struct nv_rs_rmapi_gpu_node *node, u32 minor) {{
    (void)node;
    (void)minor;
    g_read_attach_calls++;
}}

static bool g_runtime_engines = false;
static bool nv_rs_runtime_engines(void) {{
    return g_runtime_engines;
}}

{gate_fn}

{identity_fn}

{kernel_open_fn}

static struct pci_dev g_fake_pdev = {{ .dummy = 1 }};
static struct nv_rs_gpu_owner g_fake_owner = {{ .dummy = 1 }};

static void reset_counters(void) {{
    g_mutex_depth = 0;
    g_spin_depth = 0;
    g_pci_dev_get_calls = 0;
    g_runtime_start_calls = 0;
    g_gpu_open_calls = 0;
    g_read_attach_calls = 0;
    g_pr_info_calls = 0;
}}

static void setup_slot0(u32 gpu_id, u32 boot0, bool userd_live) {{
    struct nv_rs_rmapi_gpu_desc desc_val = {{ .boot0 = boot0 }};
    struct nv_rs_rmapi_gpu_desc *desc = &desc_val;
    struct nv_rs_rmapi_gpu_node *node = &nv_rs_rmapi_gpu_nodes[0];
    memset(nv_rs_rmapi_gpu_nodes, 0, sizeof(nv_rs_rmapi_gpu_nodes));
    node->live = true;
    node->gpu_id = gpu_id;
    node->pdev = &g_fake_pdev;
    node->owner = &g_fake_owner;
    {arch_stmt}
    node->userd_runtime_live = userd_live;
}}

int main(void) {{
    const u32 gpu_id = 0x00001700u;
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
    size_t i;

    for (i = 0; i < sizeof(dedicated_boot0s) / sizeof(dedicated_boot0s[0]); i++) {{
        bool dedicated = false;
        struct pci_dev *pdev;
        int rc;

        /* 1. runtime_engines=1 before USERD is live: BOTH callers must deny without touching pci_dev_get or runtime_start. */
        g_runtime_engines = true;
        setup_slot0(gpu_id, dedicated_boot0s[i], false);
        assert(nv_rs_rmapi_gpu_nodes[0].pascal_userd_gpu);

        reset_counters();
        pdev = nv_rs_rmapi_gpu_pci_get_bar1_identity(gpu_id, &dedicated);
        assert(pdev == NULL);
        assert(dedicated == true);
        assert(g_pci_dev_get_calls == 0);
        assert(g_spin_depth == 0);

        reset_counters();
        rc = nv_rs_rmapi_kernel_open_gpu(gpu_id);
        assert(rc == -EOPNOTSUPP);
        assert(g_runtime_start_calls == 0);
        assert(g_gpu_open_calls == 0);
        assert(g_read_attach_calls == 0);
        assert(g_pr_info_calls == 1);
        assert(g_mutex_depth == 0 && g_spin_depth == 0);

        /* 2. userd_runtime_live=true with runtime_engines=0: BOTH callers must still deny. */
        g_runtime_engines = false;
        setup_slot0(gpu_id, dedicated_boot0s[i], true);

        reset_counters();
        dedicated = false;
        pdev = nv_rs_rmapi_gpu_pci_get_bar1_identity(gpu_id, &dedicated);
        assert(pdev == NULL);
        assert(dedicated == true);
        assert(g_pci_dev_get_calls == 0);

        reset_counters();
        rc = nv_rs_rmapi_kernel_open_gpu(gpu_id);
        assert(rc == -EOPNOTSUPP);
        assert(g_gpu_open_calls == 0);
        assert(g_mutex_depth == 0 && g_spin_depth == 0);

        /* 3. Neither runtime_engines nor userd_runtime_live active: BOTH callers proceed. */
        g_runtime_engines = false;
        setup_slot0(gpu_id, dedicated_boot0s[i], false);

        reset_counters();
        dedicated = true;
        pdev = nv_rs_rmapi_gpu_pci_get_bar1_identity(gpu_id, &dedicated);
        assert(pdev == &g_fake_pdev);
        assert(dedicated == false);
        assert(g_pci_dev_get_calls == 1);

        reset_counters();
        rc = nv_rs_rmapi_kernel_open_gpu(gpu_id);
        assert(rc == 0);
        assert(g_runtime_start_calls == 0);
        assert(g_gpu_open_calls == 1);
        assert(g_read_attach_calls == 1);
        assert(g_mutex_depth == 0 && g_spin_depth == 0);
    }}

    /* Control GPUs (GV100, GA106): BOTH callers always allow with runtime_engines=1. */
    for (i = 0; i < sizeof(allowed_boot0s) / sizeof(allowed_boot0s[0]); i++) {{
        bool dedicated = true;
        struct pci_dev *pdev;
        int rc;

        g_runtime_engines = true;
        setup_slot0(gpu_id, allowed_boot0s[i], false);
        assert(!nv_rs_rmapi_gpu_nodes[0].pascal_userd_gpu);

        reset_counters();
        pdev = nv_rs_rmapi_gpu_pci_get_bar1_identity(gpu_id, &dedicated);
        assert(pdev == &g_fake_pdev);
        assert(dedicated == false);
        assert(g_pci_dev_get_calls == 1);

        reset_counters();
        rc = nv_rs_rmapi_kernel_open_gpu(gpu_id);
        assert(rc == 0);
        assert(g_runtime_start_calls == 1);
        assert(g_gpu_open_calls == 1);
        assert(g_read_attach_calls == 1);
        assert(g_mutex_depth == 0 && g_spin_depth == 0);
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
