#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <vector>

struct MatrixRunner {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    std::array<id<MTLComputePipelineState>,5> pipelines;
    std::array<std::vector<uint32_t>,5> bindings;
    std::array<MTLSize,5> grids;
    std::array<uint32_t,5> groups;
    std::vector<id<MTLBuffer>> buffers;
};

static void report_error(char* target,size_t size,NSString* message) {
    if(size) snprintf(target,size,"%s",message.UTF8String);
}

extern "C" void* ssd_matrix_create(const char* const* sources,const size_t* sizes,
    uint32_t buffer_count,const uint32_t* offsets,const uint32_t* bindings,
    const uint32_t* grids,const uint32_t* groups,uint32_t language,char* error,size_t error_size) {
    @autoreleasepool {
        auto r=std::make_unique<MatrixRunner>();
        r->device=MTLCreateSystemDefaultDevice();
        if(!r->device) { report_error(error,error_size,@"No Metal device");return nullptr; }
        r->queue=[r->device newCommandQueue];
        if(!r->queue) { report_error(error,error_size,@"No Metal command queue");return nullptr; }
        MTLCompileOptions* options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        options.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        options.languageVersion=(MTLLanguageVersion)language;
        for(uint32_t i=0;i<buffer_count;++i) {
            if(!sizes[i] || sizes[i]>r->device.maxBufferLength) {
                report_error(error,error_size,@"Invalid or unsupported Metal buffer length");return nullptr;
            }
            id<MTLBuffer> buffer=[r->device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared];
            if(!buffer) { report_error(error,error_size,@"Native matrix buffer allocation failed");return nullptr; }
            r->buffers.push_back(buffer);
        }
        for(uint32_t stage=0;stage<5;++stage) {
            NSError* err=nil;
            id<MTLLibrary> library=[r->device newLibraryWithSource:
                [NSString stringWithUTF8String:sources[stage]] options:options error:&err];
            if(!library) { report_error(error,error_size,err.localizedDescription);return nullptr; }
            id<MTLFunction> function=[library newFunctionWithName:@"ssd"];
            r->pipelines[stage]=[r->device newComputePipelineStateWithFunction:function error:&err];
            if(!r->pipelines[stage]) { report_error(error,error_size,err.localizedDescription);return nullptr; }
            uint32_t group_x=groups[stage];
            if(!group_x || r->pipelines[stage].maxTotalThreadsPerThreadgroup<group_x) {
                report_error(error,error_size,@"Matrix pipeline cannot execute requested threadgroup size");return nullptr;
            }
            for(uint32_t i=offsets[stage];i<offsets[stage+1];++i) {
                if(bindings[i]>=buffer_count) { report_error(error,error_size,@"Invalid matrix buffer binding");return nullptr; }
                r->bindings[stage].push_back(bindings[i]);
            }
            r->grids[stage]=MTLSizeMake(grids[stage*3],grids[stage*3+1],grids[stage*3+2]);
            r->groups[stage]=group_x;
        }
        return r.release();
    }
}

extern "C" int ssd_matrix_upload(void* handle,uint32_t index,const void* data,size_t bytes) {
    auto r=static_cast<MatrixRunner*>(handle);
    if(!r || index>=r->buffers.size() || bytes!=r->buffers[index].length) return 1;
    memcpy(r->buffers[index].contents,data,bytes);return 0;
}

extern "C" int ssd_matrix_download(void* handle,uint32_t index,size_t offset,void* data,size_t bytes) {
    auto r=static_cast<MatrixRunner*>(handle);
    if(!r || index>=r->buffers.size() || offset>r->buffers[index].length
        || bytes>r->buffers[index].length-offset) return 1;
    if(bytes) memcpy(data,static_cast<const char*>(r->buffers[index].contents)+offset,bytes);
    return 0;
}

extern "C" int ssd_matrix_run(void* handle,uint32_t repeats,double* gpu_ms,double* wall_ms,
    char* error,size_t error_size) {
    @autoreleasepool {
        auto r=static_cast<MatrixRunner*>(handle);
        if(!r || !repeats) return 1;
        auto start=std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb=[r->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder=[cb computeCommandEncoder];
        for(uint32_t repeat=0;repeat<repeats;++repeat) {
            for(uint32_t stage=0;stage<5;++stage) {
                [encoder setComputePipelineState:r->pipelines[stage]];
                for(uint32_t i=0;i<r->bindings[stage].size();++i)
                    [encoder setBuffer:r->buffers[r->bindings[stage][i]] offset:0 atIndex:i];
                [encoder dispatchThreads:r->grids[stage] threadsPerThreadgroup:MTLSizeMake(r->groups[stage],1,1)];
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        [encoder endEncoding];[cb commit];[cb waitUntilCompleted];
        *wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        *gpu_ms=(cb.GPUEndTime-cb.GPUStartTime)*1000.0;
        if(cb.status!=MTLCommandBufferStatusCompleted) {
            report_error(error,error_size,cb.error.localizedDescription);return 1;
        }
        return 0;
    }
}

extern "C" void ssd_matrix_destroy(void* handle) { delete static_cast<MatrixRunner*>(handle); }
