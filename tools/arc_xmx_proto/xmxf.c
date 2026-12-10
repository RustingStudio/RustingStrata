// xmx spv local_size M N K tileM tileN req_sg : int8 GEMM C[M][N] = sum_k A[M][K] * B[N][K], timing and a CPU spot check.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d\n", #x, r_); exit(1); } } while (0)
static VkDevice dev; static VkPhysicalDeviceMemoryProperties mp;
static VkBuffer mkbuf(size_t bytes, VkDeviceMemory *mem, void **map) {
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    VkBuffer b; CK(vkCreateBuffer(dev, &bci, 0, &b)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
    uint32_t mt = ~0u; VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { mt = i; break; }
    if (mt == ~0u) { fprintf(stderr, "no device-local host-visible memory (no ReBAR?)\n"); exit(1); }
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, mt }; CK(vkAllocateMemory(dev, &mai, 0, mem)); CK(vkBindBufferMemory(dev, b, *mem, 0));
    CK(vkMapMemory(dev, *mem, 0, VK_WHOLE_SIZE, 0, map)); return b;
}
int main(int argc, char **argv) {
    if (argc < 8) { fprintf(stderr, "usage: xmx spv local_size M N K tileM tileN req_sg\n"); return 2; }
    uint32_t wg = atoi(argv[2]), E = atoi(argv[3]), ROWS = atoi(argv[4]), K = atoi(argv[5]), TM = atoi(argv[6]), TN = atoi(argv[7]), rsg = argc > 8 ? atoi(argv[8]) : 8, cmax = argc > 9 ? atoi(argv[9]) : 70;
    FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 2; } fseek(f, 0, SEEK_END); long sl = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sl); if (fread(code, 1, sl, f) != (size_t)sl) return 2; fclose(f);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "xmx", 1, "xmx", 1, VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai };
    VkInstance inst; CK(vkCreateInstance(&ici, 0, &inst));
    uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, 0); VkPhysicalDevice pds[8]; if (np > 8) np = 8; vkEnumeratePhysicalDevices(inst, &np, pds);
    VkPhysicalDevice pd = 0; VkPhysicalDeviceProperties pp;
    for (uint32_t i = 0; i < np; i++) { vkGetPhysicalDeviceProperties(pds[i], &pp); if (strstr(pp.deviceName, "A770")) { pd = pds[i]; break; } }
    if (!pd) { fprintf(stderr, "no device\n"); return 3; }
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, 0); VkQueueFamilyProperties qp[16]; if (nq > 16) nq = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
    uint32_t qf = 0; for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    float prio = 1; VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, qf, 1, &prio };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR }; fcm.cooperativeMatrix = 1;
    VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &fcm }; f13.subgroupSizeControl = 1; f13.computeFullSubgroups = 1;
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13 }; f12.shaderInt8 = 1; f12.shaderFloat16 = 1; f12.storageBuffer8BitAccess = 1; f12.storageBuffer8BitAccess = 1; f12.vulkanMemoryModel = 1; f12.vulkanMemoryModelDeviceScope = 1;
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12 };
    const char *exts[] = { "VK_KHR_cooperative_matrix" };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qci, 0, 0, 1, exts };
    CK(vkCreateDevice(pd, &dci, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    srand(1); uint32_t *cnts = malloc(E * 4); uint32_t P = 0, ntiles = 0;
    for (uint32_t e = 0; e < E; e++) { cnts[e] = 10 + rand() % (cmax - 9); P += cnts[e]; ntiles += (cnts[e] + TM - 1) / TM; }
    VkDeviceMemory ma, mb, mt, mc; void *pa, *pb, *pt, *pc;
    VkBuffer A = mkbuf((size_t)P * K * 2, &ma, &pa), W = mkbuf((size_t)E * ROWS * K * 2, &mb, &pb), T = mkbuf((size_t)ntiles * 16, &mt, &pt), C = mkbuf((size_t)ntiles * TM * ROWS * 4, &mc, &pc);
    uint16_t *ah = pa, *wh = pb; uint32_t *tl = pt;
    static const uint16_t H[7] = { 0xC200, 0xC000, 0xBC00, 0x0000, 0x3C00, 0x4000, 0x4200 };  // -3 -2 -1 0 1 2 3
    for (size_t i = 0; i < (size_t)P * K; i++) ah[i] = H[rand() % 7];
    for (size_t i = 0; i < (size_t)E * ROWS * K; i++) wh[i] = H[rand() % 7];
    { uint32_t ti = 0, m0 = 0; for (uint32_t e = 0; e < E; e++) { for (uint32_t o = 0; o < cnts[e]; o += TM) { uint32_t c = cnts[e] - o < TM ? cnts[e] - o : TM; tl[4*ti] = e; tl[4*ti+1] = m0 + o; tl[4*ti+2] = c; tl[4*ti+3] = ti; ti++; } m0 += cnts[e]; } }
    memset(pc, 0, (size_t)ntiles * TM * ROWS * 4);
    VkDescriptorSetLayoutBinding bb[4]; for (int i = 0; i < 4; i++) bb[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo dl = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 4, bb }; VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dl, 0, &dsl));
    VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &dsl, 1, &pr }; VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, 0, &pl));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 }; VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 1, 1, &ps };
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp)); VkDescriptorSetAllocateInfo da = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, dp, 1, &dsl }; VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &da, &ds));
    VkDescriptorBufferInfo inf[4] = { { A, 0, VK_WHOLE_SIZE }, { W, 0, VK_WHOLE_SIZE }, { T, 0, VK_WHOLE_SIZE }, { C, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet w[4]; for (int i = 0; i < 4; i++) w[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &inf[i] };
    vkUpdateDescriptorSets(dev, 4, w, 0, 0);
    VkShaderModuleCreateInfo si = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, sl, code }; VkShaderModule sm; CK(vkCreateShaderModule(dev, &si, 0, &sm));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, 0, rsg };
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, 0, 0, { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &rs, 0x2 /*REQUIRE_FULL_SUBGROUPS*/, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main" }, pl };
    (void)wg;
    VkPipeline pipe; CK(vkCreateComputePipelines(dev, 0, 1, &cpi, 0, &pipe));
    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qf }; VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpci, 0, &cp));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkQueryPoolCreateInfo qpi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 0, 0, VK_QUERY_TYPE_TIMESTAMP, 2 }; VkQueryPool qpool; CK(vkCreateQueryPool(dev, &qpi, 0, &qpool));
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; VkFence fe; CK(vkCreateFence(dev, &fci, 0, &fe));
    uint32_t pcs[2] = { ROWS, K }, gx = ROWS / TN, gy = ntiles;
    double best = 1e30;
    for (int rep = 0; rep < 8; rep++) {
        CK(vkResetFences(dev, 1, &fe));
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 0, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        CK(vkBeginCommandBuffer(cb, &bi)); vkCmdResetQueryPool(cb, qpool, 0, 2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcs);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        vkCmdDispatch(cb, gx, gy, 1);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1);
        CK(vkEndCommandBuffer(cb));
        VkSubmitInfo sub = { VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb }; CK(vkQueueSubmit(q, 1, &sub, fe)); CK(vkWaitForFences(dev, 1, &fe, 1, ~0ull));
        uint64_t ts[2]; CK(vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double sec = (ts[1] - ts[0]) * pp.limits.timestampPeriod / 1e9;
        if (rep >= 2 && sec < best) best = sec;
    }
    int bad = 0; float *c = pc; srand(7);
    #define H2F(h) ((h)==0xC200?-3.f:(h)==0xC000?-2.f:(h)==0xBC00?-1.f:(h)==0x3C00?1.f:(h)==0x4000?2.f:(h)==0x4200?3.f:0.f)
    for (int t = 0; t < 300; t++) {
        uint32_t ti = rand() % ntiles, r = rand() % TM, n = rand() % ROWS; uint32_t e = tl[4*ti], m0 = tl[4*ti+1], cn = tl[4*ti+2];
        if (r >= cn) continue; double s2 = 0;
        for (uint32_t k = 0; k < K; k++) s2 += H2F(ah[(size_t)(m0 + r) * K + k]) * H2F(wh[((size_t)e * ROWS + n) * K + k]);
        float got = c[((size_t)ti * TM + r) * ROWS + n];
        if (got != (float)s2) { if (bad < 3) fprintf(stderr, "mismatch tile %u r %u n %u: %g expected %g\n", ti, r, n, got, s2); bad++; }
    }
    double ops = 2.0 * P * ROWS * K;
    printf("E=%u P=%u tiles=%u rows=%u K=%u tile %ux%u wg %u: %.3f ms  %.2f useful TFLOPS  %s\n", E, P, ntiles, ROWS, K, TM, TN, wg, best * 1e3, ops / best / 1e12, bad ? "WRONG" : "ok");
    return bad ? 1 : 0;
}
