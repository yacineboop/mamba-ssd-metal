#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstring>
#include <vector>

struct Runner {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    std::vector<id<MTLBuffer>> buffers;
    MTLSize grid;
};

extern "C" void* ssd_create(const char* source, const size_t* sizes, int count,
                            uint32_t channels, uint32_t batch_heads,
                            char* error, size_t error_size) {
    @autoreleasepool {
        auto fail = [&](NSString* message) -> void* {
            if (error_size) snprintf(error, error_size, "%s", message.UTF8String);
            return nullptr;
        };
        auto r = new Runner;
        r->device = MTLCreateSystemDefaultDevice();
        if (!r->device) { delete r; return fail(@"No Metal device"); }
        NSError* err = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        id<MTLLibrary> library = [r->device newLibraryWithSource:
            [NSString stringWithUTF8String:source] options:options error:&err];
        if (!library) { delete r; return fail(err.localizedDescription); }
        r->pipeline = [r->device newComputePipelineStateWithFunction:
            [library newFunctionWithName:@"ssd"] error:&err];
        if (!r->pipeline) { delete r; return fail(err.localizedDescription); }
        r->queue = [r->device newCommandQueue];
        r->grid = MTLSizeMake(32, channels, batch_heads);
        for (int i=0; i<count; ++i) {
            id<MTLBuffer> buffer = [r->device newBufferWithLength:sizes[i]
                options:MTLResourceStorageModeShared];
            if (!buffer) { delete r; return fail(@"Metal buffer allocation failed"); }
            r->buffers.push_back(buffer);
        }
        return r;
    }
}

extern "C" void ssd_upload(void* handle, int index, const void* data, size_t bytes) {
    auto r = static_cast<Runner*>(handle);
    if (bytes == r->buffers[index].length) memcpy(r->buffers[index].contents, data, bytes);
}

extern "C" void ssd_download(void* handle, int index, void* data, size_t bytes) {
    auto r = static_cast<Runner*>(handle);
    if (bytes == r->buffers[index].length) memcpy(data, r->buffers[index].contents, bytes);
}

extern "C" int ssd_run(void* handle, int repeats, double* gpu_ms, double* wall_ms) {
    @autoreleasepool {
        auto r = static_cast<Runner*>(handle);
        auto start = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [r->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
        [encoder setComputePipelineState:r->pipeline];
        for (size_t i=0; i<r->buffers.size(); ++i)
            [encoder setBuffer:r->buffers[i] offset:0 atIndex:i];
        for (int i=0; i<repeats; ++i)
            [encoder dispatchThreads:r->grid threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [encoder endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        *wall_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        *gpu_ms = (cb.GPUEndTime-cb.GPUStartTime)*1000.0;
        return cb.status == MTLCommandBufferStatusCompleted ? 0 : 1;
    }
}

extern "C" void ssd_destroy(void* handle) { delete static_cast<Runner*>(handle); }
