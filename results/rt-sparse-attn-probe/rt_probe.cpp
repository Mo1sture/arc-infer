// rt_probe.cpp — Intel RTU sparse-attention feasibility probe (Arc Pro B50 / Xe2)
//
// Measures the JUNO++/RTSpMSpM "ray x box intersection = similarity match"
// mapping on the B50's 16 RT units two ways:
//   1. RTU hardware path  — Vulkan compute + inline ray query (VK_KHR_ray_query)
//                          against an AABB-only BLAS/TLAS (fixed-function BVH
//                          traversal + box intersection in the RTA).
//   2. XVE software path  — manual BVH traversal + slab box test on the vector
//                          engine (the "no RT core" baseline).
//
// Scene: N sparse boxes (sparse-matrix / top-k-attention analogue). Rays cast
// along +z from a plane (JUNO++ query-ray mapping), finite tmax.
//
// Build: g++ -O2 rt_probe.cpp -o rt_probe -lvulkan
// Run:   ./rt_probe [nBoxes] [raysPerDispatch] [dispatches]

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>

static const uint32_t WG = 256;

struct Box { float cx, cy, cz, hx, hy, hz; };
struct NodeRec { bool leaf; int axis, a, b, start, end; };

static std::vector<NodeRec> g_nodes;
static std::vector<float>   g_nodeAabbs;   // 6 floats/node: minx,miny,minz,maxx,maxy,maxz
static std::vector<Box>     g_boxes;

static void build_bvh(int start, int end, int depth) {
    int ni = (int)g_nodes.size();
    g_nodes.push_back(NodeRec{});
    float nmin[3] = {1e30f,1e30f,1e30f}, nmax[3] = {-1e30f,-1e30f,-1e30f};
    for (int i = start; i < end; ++i) {
        const Box& b = g_boxes[i];
        float lo[3] = {b.cx-b.hx, b.cy-b.hy, b.cz-b.hz};
        float hi[3] = {b.cx+b.hx, b.cy+b.hy, b.cz+b.hz};
        for (int k = 0; k < 3; ++k) { nmin[k]=std::min(nmin[k],lo[k]); nmax[k]=std::max(nmax[k],hi[k]); }
    }
    g_nodeAabbs.push_back(nmin[0]); g_nodeAabbs.push_back(nmin[1]); g_nodeAabbs.push_back(nmin[2]);
    g_nodeAabbs.push_back(nmax[0]); g_nodeAabbs.push_back(nmax[1]); g_nodeAabbs.push_back(nmax[2]);

    const int LEAF = 4;
    if (end - start <= LEAF || depth > 30) {
        g_nodes[ni].leaf = true; g_nodes[ni].start = start; g_nodes[ni].end = end;
        g_nodes[ni].a = g_nodes[ni].b = -1;
        return;
    }
    int axis = 0; float widest = 0;
    for (int k = 0; k < 3; ++k) { float e = nmax[k]-nmin[k]; if (e > widest) { widest = e; axis = k; } }
    int mid = start + (end - start) / 2;
    std::nth_element(g_boxes.begin()+start, g_boxes.begin()+mid, g_boxes.begin()+end,
        [&](const Box& x, const Box& y) {
            float cx[3]={x.cx,x.cy,x.cz}, cy[3]={y.cx,y.cy,y.cz};
            return cx[axis] < cy[axis];
        });
    int left  = (int)g_nodes.size();
    build_bvh(start, mid, depth + 1);
    int right = (int)g_nodes.size();
    build_bvh(mid, end, depth + 1);
    g_nodes[ni].leaf = false; g_nodes[ni].axis = axis;
    g_nodes[ni].a = left; g_nodes[ni].b = right;
}

static VkInstance g_inst;
static VkPhysicalDevice g_phys;
static VkDevice g_dev;
static VkQueue g_queue;
static uint32_t g_qfam = 0;
static VkCommandPool g_pool;

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) { fprintf(stderr, "Vulkan error %d at %s\n", (int)r, what); exit(1); }
}

static uint32_t pick_mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(g_phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return 0;
}

static VkBuffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf; check(vkCreateBuffer(g_dev, &bi, nullptr, &buf), "create_buffer");
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_dev, buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (data) want |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    ai.memoryTypeIndex = pick_mem_type(mr.memoryTypeBits, want);
    VkDeviceMemory mem; check(vkAllocateMemory(g_dev, &ai, nullptr, &mem), "alloc_mem");
    vkBindBufferMemory(g_dev, buf, mem, 0);
    if (data) { void* p; vkMapMemory(g_dev, mem, 0, size, 0, &p); memcpy(p, data, (size_t)size); vkUnmapMemory(g_dev, mem); }
    return buf;
}

static PFN_vkGetBufferDeviceAddressKHR pGetAddr = nullptr;
static PFN_vkGetAccelerationStructureBuildSizesKHR pGetASSizes = nullptr;
static PFN_vkCreateAccelerationStructureKHR pCreateAS = nullptr;
static PFN_vkCmdBuildAccelerationStructuresKHR pCmdBuildAS = nullptr;
static VkDeviceAddress buf_addr(VkBuffer b) {
    VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bi.buffer = b;
    return pGetAddr(g_dev, &bi);
}

static void dbg(const char* s) { fprintf(stderr, "[dbg] %s\n", s); fflush(stderr); }
static double g_blasBuildMs = 0.0, g_tlasBuildMs = 0.0;

int main(int argc, char** argv) {
    int nBoxes     = argc > 1 ? atoi(argv[1]) : 1024;
    int raysPerD   = argc > 2 ? atoi(argv[2]) : 16384;
    int dispatches = argc > 3 ? atoi(argv[3]) : 64;

    // ---- scene ----
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> ux(-0.45f, 1.45f), uy(-0.45f, 1.45f), uz(0.0f, 1.0f);
    g_boxes.resize(nBoxes);
    for (auto& b : g_boxes) { b.cx=ux(rng); b.cy=uy(rng); b.cz=uz(rng); b.hx=b.hy=b.hz=0.05f; }
    build_bvh(0, nBoxes, 0);

    std::vector<float> boxData; boxData.reserve(nBoxes*6);
    for (const auto& b : g_boxes) {
        boxData.push_back(b.cx-b.hx); boxData.push_back(b.cy-b.hy); boxData.push_back(b.cz-b.hz);
        boxData.push_back(b.cx+b.hx); boxData.push_back(b.cy+b.hy); boxData.push_back(b.cz+b.hz);
    }
    std::vector<uint32_t> nodeData; nodeData.reserve(g_nodes.size()*8);
    for (const auto& n : g_nodes) {
        nodeData.push_back(n.leaf ? 1u : 0u);
        nodeData.push_back((uint32_t)n.axis);
        nodeData.push_back((uint32_t)n.a);
        nodeData.push_back((uint32_t)n.b);
        nodeData.push_back((uint32_t)n.start);
        nodeData.push_back((uint32_t)n.end);
        nodeData.push_back(0u); nodeData.push_back(0u);
    }

    printf("scene: nBoxes=%d  bvh nodes=%zu  first-box=(%g,%g,%g,h=%g)\n", nBoxes, g_nodes.size(), g_boxes[0].cx, g_boxes[0].cy, g_boxes[0].cz, g_boxes[0].hx);
    // ---- Vulkan init ----
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    check(vkCreateInstance(&ici, nullptr, &g_inst), "instance");
    uint32_t nd = 0; vkEnumeratePhysicalDevices(g_inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd); vkEnumeratePhysicalDevices(g_inst, &nd, devs.data());
    g_phys = devs[0];
    for (auto d : devs) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d,&p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { g_phys = d; break; } }

    const char* devExts[] = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
    };
    uint32_t nf = 0; vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &nf, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nf); vkGetPhysicalDeviceQueueFamilyProperties(g_phys, &nf, qf.data());
    for (uint32_t i = 0; i < nf; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g_qfam = i; break; }
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = g_qfam; qci.queueCount = 1; qci.pQueuePriorities = &qprio;

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    rtf.rayTracingPipeline = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    asf.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR rqf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    rqf.rayQuery = VK_TRUE;
    VkPhysicalDeviceBufferDeviceAddressFeatures bdf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    bdf.bufferDeviceAddress = VK_TRUE;
    asf.pNext = &rqf; rqf.pNext = &bdf; rtf.pNext = &asf;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 4; dci.ppEnabledExtensionNames = devExts;
    dci.pNext = &rtf;
    check(vkCreateDevice(g_phys, &dci, nullptr, &g_dev), "device");
    vkGetDeviceQueue(g_dev, g_qfam, 0, &g_queue);
    pGetAddr = (PFN_vkGetBufferDeviceAddressKHR)vkGetDeviceProcAddr(g_dev, "vkGetBufferDeviceAddressKHR");
    pGetASSizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(g_dev, "vkGetAccelerationStructureBuildSizesKHR");
    pCreateAS = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(g_dev, "vkCreateAccelerationStructureKHR");
    pCmdBuildAS = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(g_dev, "vkCmdBuildAccelerationStructuresKHR");
    if (!pGetASSizes || !pCreateAS || !pCmdBuildAS) { fprintf(stderr, "missing AS procs\n"); exit(1); }

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = g_qfam; pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    check(vkCreateCommandPool(g_dev, &pci, nullptr, &g_pool), "pool");

    // ---- buffers ----
    VkDeviceSize boxSz = boxData.size()*4, nodeSz = nodeData.size()*4,
                 naSz = g_nodeAabbs.size()*4, hitSz = (VkDeviceSize)raysPerD*4;
    VkBuffer boxBuf  = create_buffer(boxSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, boxData.data());
    VkBuffer nodeBuf = create_buffer(nodeSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nodeData.data());
    VkBuffer naBuf   = create_buffer(naSz,   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, g_nodeAabbs.data());
    VkBuffer hitBuf  = create_buffer(hitSz,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, nullptr);

    dbg("blas-start");
    // ---- BLAS (AABB geometry) ----
    std::vector<VkAabbPositionsKHR> aabbs(nBoxes);
    for (int i = 0; i < nBoxes; ++i) {
        aabbs[i].minX=boxData[i*6+0]; aabbs[i].minY=boxData[i*6+1]; aabbs[i].minZ=boxData[i*6+2];
        aabbs[i].maxX=boxData[i*6+3]; aabbs[i].maxY=boxData[i*6+4]; aabbs[i].maxZ=boxData[i*6+5];
    }
    VkBuffer aabbBuf = create_buffer(nBoxes*sizeof(VkAabbPositionsKHR),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        aabbs.data());

    VkAccelerationStructureGeometryAabbsDataKHR aabbData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR};
    aabbData.data.deviceAddress = buf_addr(aabbBuf);
    aabbData.stride = sizeof(VkAabbPositionsKHR);
    VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geo.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    geo.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geo.geometry.aabbs = aabbData;

    VkAccelerationStructureBuildRangeInfoKHR range{(uint32_t)nBoxes, 0, 0, 0};
    VkAccelerationStructureBuildGeometryInfoKHR bgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1; bgi.pGeometries = &geo;

    VkAccelerationStructureBuildSizesInfoKHR szs{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    dbg("blas-sizes");
    uint32_t maxPrim = (uint32_t)nBoxes; pGetASSizes(g_dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &maxPrim, &szs);

    dbg("blas-create-buf");
    VkBuffer blasBuf = create_buffer(szs.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, nullptr);
    VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    asci.size = szs.accelerationStructureSize; asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR; asci.buffer = blasBuf;
    VkAccelerationStructureKHR blas;
    check(pCreateAS(g_dev, &asci, nullptr, &blas), "blas");
    dbg("blas-created");

    VkBuffer scratchBuf = create_buffer(szs.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, nullptr);

    bgi.dstAccelerationStructure = blas;
    bgi.scratchData.deviceAddress = buf_addr(scratchBuf);
    {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = g_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer c; check(vkAllocateCommandBuffers(g_dev, &ai, &c), "alloc_cb");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(c, &bi), "begin_cb");
        VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
        pCmdBuildAS(c, 1, &bgi, &pRange);
        check(vkEndCommandBuffer(c), "end_cb");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &c;
        auto tb0 = std::chrono::steady_clock::now();
        check(vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE), "submit_blas");
        check(vkQueueWaitIdle(g_queue), "wait_blas");
        g_blasBuildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        vkFreeCommandBuffers(g_dev, g_pool, 1, &c);
    }

    dbg("tlas-start");
    // ---- TLAS ----
    VkAccelerationStructureInstanceKHR inst{};
    inst.transform = { {1,0,0,0, 0,1,0,0, 0,0,1,0} };
    inst.instanceCustomIndex = 0; inst.mask = 0xFF;
    inst.instanceShaderBindingTableRecordOffset = 0;
    inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    inst.accelerationStructureReference = buf_addr(blasBuf);

    VkBuffer instBuf = create_buffer(sizeof(inst),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        &inst);
    VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    instData.arrayOfPointers = VK_FALSE;
    instData.data.deviceAddress = buf_addr(instBuf);
    VkAccelerationStructureGeometryKHR tgeo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    tgeo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tgeo.flags = 0;
    tgeo.geometry.instances = instData;

    VkAccelerationStructureBuildRangeInfoKHR trange{1, 0, 0, 0};
    VkAccelerationStructureBuildGeometryInfoKHR tbg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    tbg.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tbg.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    tbg.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    tbg.geometryCount = 1; tbg.pGeometries = &tgeo;
    VkAccelerationStructureBuildSizesInfoKHR tszs{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    dbg("tlas-sizes");
    uint32_t maxInst = 1; pGetASSizes(g_dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tbg, &maxInst, &tszs);

    VkBuffer tlasBuf = create_buffer(tszs.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, nullptr);
    VkAccelerationStructureCreateInfoKHR tasci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    tasci.size = tszs.accelerationStructureSize; tasci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR; tasci.buffer = tlasBuf;
    VkAccelerationStructureKHR tlas;
    check(pCreateAS(g_dev, &tasci, nullptr, &tlas), "tlas");
    dbg("tlas-created");

    tbg.dstAccelerationStructure = tlas;
    tbg.scratchData.deviceAddress = buf_addr(scratchBuf);
    {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = g_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer c; check(vkAllocateCommandBuffers(g_dev, &ai, &c), "alloc_cb2");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(c, &bi), "begin_cb2");
        VkAccelerationStructureBuildRangeInfoKHR* pRange = &trange;
        pCmdBuildAS(c, 1, &tbg, &pRange);
        check(vkEndCommandBuffer(c), "end_cb2");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &c;
        auto tt0 = std::chrono::steady_clock::now();
        check(vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE), "submit_tlas");
        check(vkQueueWaitIdle(g_queue), "wait_tlas");
        g_tlasBuildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
        vkFreeCommandBuffers(g_dev, g_pool, 1, &c);
    }

    dbg("dsl-start");
    // ---- descriptor set: [0]=TLAS, [1]=boxData, [2]=nodeData, [3]=nodeAabbs, [4]=hits ----
    VkDescriptorSetLayoutBinding dsl[5];
    for (int i = 0; i < 5; ++i) {
        dsl[i].binding = (uint32_t)i;
        dsl[i].descriptorType = (i == 0) ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dsl[i].descriptorCount = 1; dsl[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; dsl[i].pImmutableSamplers = nullptr;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 5; dslci.pBindings = dsl;
    VkDescriptorSetLayout dslayout;
    check(vkCreateDescriptorSetLayout(g_dev, &dslci, nullptr, &dslayout), "dslayout");
    dbg("dslayout-ok");
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dslayout;
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout playout;
    check(vkCreatePipelineLayout(g_dev, &plci, nullptr, &playout), "playout");
    dbg("playout-ok");

    VkDescriptorPoolSize dps[5] = {
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 2; dpci.poolSizeCount = 5; dpci.pPoolSizes = dps;
    VkDescriptorPool dpool;
    check(vkCreateDescriptorPool(g_dev, &dpci, nullptr, &dpool), "dpool");
    dbg("dpool-ok");
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dslayout;
    VkDescriptorSet dset;
    check(vkAllocateDescriptorSets(g_dev, &dsai, &dset), "dset");
    dbg("dset-ok");

    VkWriteDescriptorSetAccelerationStructureKHR wrAs{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    wrAs.accelerationStructureCount = 1; wrAs.pAccelerationStructures = &tlas;
    VkDescriptorBufferInfo dbi[4];
    VkBuffer bufs4[4] = {boxBuf, nodeBuf, naBuf, hitBuf};
    for (int i = 0; i < 4; ++i) { dbi[i].buffer = bufs4[i]; dbi[i].offset = 0; dbi[i].range = VK_WHOLE_SIZE; }
    VkWriteDescriptorSet writes[5] = {};
    for (int i = 0; i < 5; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = dset; writes[i].dstBinding = (uint32_t)i;
        writes[i].descriptorCount = 1;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR; writes[0].pNext = &wrAs;
    for (int i = 0; i < 4; ++i) {
        writes[i+1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i+1].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(g_dev, 5, writes, 0, nullptr);
    dbg("writes-ok");

    // ---- pipelines ----
    auto load_spv = [&](const char* path) -> VkShaderModule {
        FILE* f = fopen(path, "rb"); if (!f) { fprintf(stderr, "no %s\n", path); exit(1); }
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        std::vector<char> buf(sz); if (fread(buf.data(), 1, sz, f) != (size_t)sz) { fprintf(stderr,"read err\n"); exit(1); } fclose(f);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = (uint32_t)sz; smci.pCode = (const uint32_t*)buf.data();
        VkShaderModule m; check(vkCreateShaderModule(g_dev, &smci, nullptr, &m), "shader_module");
        return m;
    };
    auto make_pipe = [&](VkShaderModule mod) -> VkPipeline {
        VkPipelineShaderStageCreateInfo ssi{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        ssi.stage = VK_SHADER_STAGE_COMPUTE_BIT; ssi.module = mod; ssi.pName = "main";
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = ssi; cpci.layout = playout;
        VkPipeline p; check(vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p), "pipe");
        return p;
    };
    dbg("pipelines");
    VkPipeline pipeRq = make_pipe(load_spv("rt_rayquery.spv"));
    VkPipeline pipeSw = make_pipe(load_spv("rt_sw_bvh.spv"));
    VkPipeline pipeBf = make_pipe(load_spv("rt_sw_brute.spv"));

    // One command buffer holding all dispatches, single submit+wait: the
    // per-dispatch host tax (~13 us) would otherwise dominate small kernels.
    auto run = [&](VkPipeline pipe, const char* name) -> double {
        uint32_t groups = (uint32_t)((raysPerD + WG - 1) / WG);
        auto record = [&](VkCommandBuffer c) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(c, &bi);
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, nullptr);
            for (int d = 0; d < dispatches; ++d) {
                uint32_t pcs[2] = {(uint32_t)(d * raysPerD), (uint32_t)nBoxes};
                vkCmdPushConstants(c, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pcs);
                vkCmdDispatch(c, groups, 1, 1);
            }
            vkEndCommandBuffer(c);
        };
        auto one = [&]() {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = g_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
            VkCommandBuffer c; vkAllocateCommandBuffers(g_dev, &ai, &c);
            record(c);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1; si.pCommandBuffers = &c;
            vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(g_queue);
            vkFreeCommandBuffers(g_dev, g_pool, 1, &c);
        };
        one();  // warmup
        auto t0 = std::chrono::steady_clock::now();
        one();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("%-16s %9.3f ms (%d dispatches) | %9.2f Mray/s | %7.3f us/dispatch\n",
            name, ms, dispatches, (double)raysPerD*dispatches/(ms/1000.0)/1e6, ms*1000.0/dispatches);
        return ms;
    };

    // ---- sanity readback helper (software packs (tests<<16)|hits; RTU stores plain hits) ----
    auto readSanity = [&](const char* label) {
        VkBuffer hostBuf; VkDeviceMemory hostMem;
        {
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = hitSz; bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            check(vkCreateBuffer(g_dev, &bi, nullptr, &hostBuf), "host_buf");
            VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_dev, hostBuf, &mr);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = mr.size;
            ai.memoryTypeIndex = pick_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            check(vkAllocateMemory(g_dev, &ai, nullptr, &hostMem), "host_mem");
            vkBindBufferMemory(g_dev, hostBuf, hostMem, 0);
        }
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = g_pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer c; vkAllocateCommandBuffers(g_dev, &ai, &c);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(c, &bi);
        VkBufferCopy cp{0, 0, hitSz};
        vkCmdCopyBuffer(c, hitBuf, hostBuf, 1, &cp);
        vkEndCommandBuffer(c);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &c;
        vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(g_queue);
        std::vector<uint32_t> hits(raysPerD);
        void* p; vkMapMemory(g_dev, hostMem, 0, hitSz, 0, &p);
        memcpy(hits.data(), p, hitSz);
        vkUnmapMemory(g_dev, hostMem);
        double sumHits = 0, sumTests = 0;
        for (uint32_t h : hits) { sumHits += (h & 0xFFFFu); sumTests += (h >> 16); }
        printf("sanity (%s): hits/ray = %.3f | box-tests/ray = %.3f\n",
            label, sumHits/raysPerD, sumTests/raysPerD);
        vkDestroyBuffer(g_dev, hostBuf, nullptr);
        vkFreeMemory(g_dev, hostMem, nullptr);
    };
    dbg("run-rq");
    double msRq = run(pipeRq, "RTU ray-query");
    readSanity("RTU ray-query");
    dbg("run-sw");
    double msSw = run(pipeSw, "XVE software BVH");
    readSanity("XVE software BVH");
    dbg("sanity-sw-done");
    dbg("run-bf");
    double msBf = run(pipeBf, "XVE brute force");
    readSanity("XVE brute force");

    printf("\n== summary ==\n");
    printf("nBoxes=%d  raysPerDispatch=%d  dispatches=%d\n", nBoxes, raysPerD, dispatches);
    printf("blas_build_ms=%.3f  tlas_build_ms=%.3f (Mesa software BVH build)\n", g_blasBuildMs, g_tlasBuildMs);
    printf("RTU ray-query  : %.3f ms  (%.2f Mray/s)\n", msRq, (double)raysPerD*dispatches/(msRq/1000.0)/1e6);
    printf("XVE software   : %.3f ms  (%.2f Mray/s)\n", msSw, (double)raysPerD*dispatches/(msSw/1000.0)/1e6);
    printf("XVE brute      : %.3f ms  (%.2f Mray/s)\n", msBf, (double)raysPerD*dispatches/(msBf/1000.0)/1e6);
    printf("speedup RTU vs XVE-software = %.2fx | vs XVE-brute = %.2fx\n", msSw/msRq, msBf/msRq);
    return 0;
}
