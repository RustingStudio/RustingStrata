#include <vulkan/vulkan.h>
#include <stdio.h>
#include <string.h>
static const char *ct(int t) { switch (t) { case 0: return "f16"; case 1: return "f32"; case 2: return "f64"; case 3: return "s8"; case 4: return "s16"; case 5: return "s32"; case 6: return "s64"; case 7: return "u8"; case 8: return "u16"; case 9: return "u32"; case 10: return "u64"; default: return "?"; } }
int main(void) {
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "q", 1, "q", 1, VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai };
    VkInstance inst; if (vkCreateInstance(&ici, 0, &inst)) return 1;
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, 0); VkPhysicalDevice pds[8]; if (n > 8) n = 8; vkEnumeratePhysicalDevices(inst, &n, pds);
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p); if (!strstr(p.deviceName, "A770")) continue;
        uint32_t c = 0; fn(pds[i], &c, 0); VkCooperativeMatrixPropertiesKHR pr[64]; if (c > 64) c = 64;
        for (uint32_t k = 0; k < c; k++) { pr[k].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR; pr[k].pNext = 0; }
        fn(pds[i], &c, pr);
        printf("%s: %u cooperative matrix shapes\n", p.deviceName, c);
        for (uint32_t k = 0; k < c; k++) printf("  M=%u N=%u K=%u  A=%s B=%s C=%s Result=%s scope=%d sat=%d\n", pr[k].MSize, pr[k].NSize, pr[k].KSize, ct(pr[k].AType), ct(pr[k].BType), ct(pr[k].CType), ct(pr[k].ResultType), pr[k].scope, pr[k].saturatingAccumulation);
    }
    return 0;
}
