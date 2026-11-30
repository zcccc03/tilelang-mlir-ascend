"""Self-contained BF16/MXFP8 GroupGEMM for Ascend950PR_9579.

Run this file directly with --help. Device scheduling, pipeline, native
block scales, native simulator launcher and correctness tests are all here.
Only public TileLang APIs and ordinary host-side test libraries are used.
"""

from dataclasses import dataclass
from functools import lru_cache


# Whole-candidate selection per dtype; never selected by runtime shape.
SELECTED_VARIANTS = {"bfloat16": "reuse_stream", "float8_e4m3fn": "large_deep"}


@dataclass(frozen=True)
class KernelConfig:
    block_m: int = 128
    block_n: int = 128
    block_k: int = 256
    mad_k: int = 64
    stages: int = 2
    staged: bool = True
    cores: int = 28
    mad_n: int = 128
    reuse_a: bool = False
    parallel_groups: bool = False
    n_ring: bool = False
    stream_output: bool = False
    compute_stage: int = 1
    scale_first: bool = False


def configuration(dtype, variant="selected"):
    fp8 = dtype == "float8_e4m3fn"
    if dtype not in ("bfloat16", "float8_e4m3fn"):
        raise ValueError("supported inputs: BF16 and E4M3FN with K32 UE8M0 scales")
    if variant == "selected":
        variant = SELECTED_VARIANTS[dtype]
    configs = {
        "base": (128, 128, 256, 2, False),
        "pipe": (128, 128, 256, 2, True),
        "wide": (128, 256, 256, 2, True),
        "large": (256, 256, 256, 2, True),
        "large_deep": (256, 256, 256, 3 if fp8 else 2, True),
        "scale_first": (256, 256, 256, 3 if fp8 else 2, True),
        "large_short": (256, 256, 128, 4, True),
        "lookahead": (256, 256, 128, 4, True),
        "rect": (256, 128, 256, 2, True),
        "rect_stream": (256, 128, 512 if fp8 else 256, 2, True),
        "k128": (128, 128, 128, 2, True),
        "k512": (128, 128, 512, 2, True),
        "deep": (128, 128, 256, 3, True),
        "reuse": (128, 512, 256 if fp8 else 128, 2, True),
        "group": (128, 128, 256, 2, True),
        "mad": (128, 128, 256, 2, True),
        "group_mad": (128, 128, 256, 2, True),
        "reuse_bring": (128, 512, 256 if fp8 else 128, 2, True),
        "reuse_stream": (128, 512, 256 if fp8 else 128, 2, True),
        "stream_deep": (128, 512, 256 if fp8 else 128, 3, True),
        "stream_group": (128, 512, 256 if fp8 else 128, 2, True),
        "deep_group": (256, 256, 256, 3 if fp8 else 2, True),
    }
    if variant not in configs:
        raise ValueError("unknown static tuning variant")
    bm, bn, bk, stages, staged = configs[variant]
    reuse_a = variant in ("reuse", "reuse_bring", "reuse_stream", "stream_group", "stream_deep")
    mad_n = 128 if reuse_a else bn
    mad_k = (
        (256 if fp8 else 128)
        if variant in ("reuse", "reuse_bring", "reuse_stream", "stream_group", "stream_deep", "mad", "group_mad")
        else (128 if fp8 else 64)
    )
    # Two independent L0 data slots; scale handles share their slot epochs.
    size = 1 if fp8 else 2
    if 2 * max(bm, mad_n) * mad_k * size > 65536:
        mad_k = 64
    l1 = stages * (bm + bn) * bk * size + (stages * (bm + bn) * (bk // 64) * 2 if fp8 else 0)
    if l1 > 524288 or 4 * bm * bn > 262144:
        raise ValueError("static tile/ring exceeds target L1/L0C capacity")
    return KernelConfig(
        bm,
        bn,
        bk,
        mad_k,
        stages,
        staged,
        28,
        mad_n,
        reuse_a,
        True,  # Runtime g>=cores ownership is enabled for every U2 geometry.
        variant in ("reuse_bring", "reuse_stream", "stream_group", "stream_deep"),
        variant in ("reuse_stream", "stream_group", "stream_deep"),
        2 if variant == "lookahead" else 1,
        variant == "scale_first",
    )


def make_kernel(dtype="bfloat16", variant="selected"):
    import tilelang.ascend.language as T

    cfg = configuration(dtype, variant)
    bm, bn, bk, mk = cfg.block_m, cfg.block_n, cfg.block_k, cfg.mad_k
    mn = cfg.mad_n
    fp8 = dtype == "float8_e4m3fn"
    n, g = T.dynamic("shape_n"), T.dynamic("num_groups")
    ar, ac, br, bc, dr, sar, sac, sbr = (T.dynamic(x) for x in
        ("a_rows", "a_cols", "b_rows", "b_cols", "d_rows", "sa_rows", "sa_cols", "sb_rows"))

    @T.prim_func
    def group_gemm(
        A: T.Tensor((ar, ac), dtype),
        B: T.Tensor((br, bc), dtype),
        D: T.Tensor((dr, n), "bfloat16"),
        Group: T.Tensor((g,), "int32"),
        SA: T.Tensor((sar, sac), "int16") if fp8 else None,
        SB: T.Tensor((sbr, n), "int16") if fp8 else None,
        m: T.int32,
        k: T.int32,
        group_axis: T.int32,
    ):
        T.assume(m > 0)
        T.assume(n > 0)
        T.assume(k > 0)
        T.assume(g > 0)
        with T.Kernel(cfg.cores) as core:
            a1 = T.alloc_l1((bm, bk), dtype)
            b1 = T.alloc_l1((bn, bk), dtype)
            a0 = T.alloc_l0a((bm, mk), dtype)
            b0 = T.alloc_l0b((2, mn, mk) if cfg.n_ring else (mn, mk), dtype)
            c0 = T.alloc_l0c((bn // mn, bm, mn), "float32")
            sa1 = T.alloc_l1((bm, bk // 64), "int16") if fp8 else None
            sb1 = T.alloc_l1((bn, bk // 64), "int16") if fp8 else None
            sa0 = T.alloc_l0a_sf(a0, sf_dtype="int16") if fp8 else None
            sb0 = T.alloc_l0b_sf(b0, sf_dtype="int16") if fp8 else None
            # GEMM lowering exposes opaque L0 handles in this checkout;
            # use iteration epochs rather than unsupported write counters.
            T.annotate_buffer_versions({a1: cfg.stages, b1: cfg.stages, a0: 2, b0: 1 if cfg.n_ring else 2, c0: 1})
            if fp8:
                T.annotate_buffer_versions({sa1: cfg.stages, sb1: cfg.stages})
            # Runtime group ownership keeps the matrix/pipeline body shared.
            owner_mode = g >= cfg.cores
            expert_start = T.Select(owner_mode, core, 0)
            expert_stride = T.Select(owner_mode, cfg.cores, 1)
            tile_stride = T.Select(owner_mode, 1, cfg.cores)
            expert_iters = T.ceildiv(T.max(g - expert_start, 0), expert_stride)
            start = T.alloc_var("int32", init=0)
            task_base = T.alloc_var("int32", init=0)
            first = T.alloc_var("int32", init=0)
            for group_index in T.serial(expert_iters):
                expert = expert_start + group_index * expert_stride
                if expert < g:
                    if owner_mode:
                        if expert > 0:
                            start = T.ceildiv(Group[expert - 1], 256) * 256
                        else:
                            start = 0
                    end = Group[expert]
                    T.assume(end >= start)
                    T.assume(end <= T.Select(group_axis == 0, m, k))
                    # Frozen finite scales and zero input padding permit computing all M storage rows.
                    output_end = T.Select(group_axis == 0, T.min(m, T.ceildiv(end, 256)*256), m)
                    rows = T.Select(group_axis == 0, output_end-start, m)
                    reduction = T.Select(group_axis == 0, k, end-start)
                    mt = T.ceildiv(rows, bm)
                    nt = T.ceildiv(n, bn)
                    count = mt * nt
                    if owner_mode:
                        first = 0
                    else:
                        first = (core + cfg.cores - task_base % cfg.cores) % cfg.cores
                    num_tasks = T.ceildiv(T.max(count - first, 0), tile_stride)
                    for task_index in T.serial(num_tasks):
                        task = first + task_index * tile_stride
                        row = T.Select(group_axis == 0, start, 0) + (task // nt)*bm
                        outrow = T.Select(group_axis == 0, row, expert*m+row)
                        col = (task % nt) * bn
                        rm = T.min(bm, output_end-row)
                        rn = T.min(bn, n - col)
                        T.assume(rm > 0)
                        T.assume(rm <= bm)
                        T.assume(rn > 0)
                        T.assume(rn <= bn)
                        for kt in T.Pipelined(T.ceildiv(reduction, bk), num_stages=cfg.stages, annotations={"enable_offset": cfg.staged}):
                            kk = kt * bk
                            rk = T.min(bk, reduction-kk)
                            q = T.Select(group_axis == 0, 0, start)+kk
                            pair = q//64
                            bpair = T.Select(group_axis == 0, expert*T.ceildiv(k,64), 0)+pair
                            T.assume(rk > 0)
                            T.assume(rk <= bk)
                            with T.Stage(0):
                                if fp8 and cfg.scale_first:
                                    T.copy(
                                        SA[pair : pair + T.ceildiv(rk, 64), row : row + rm],
                                        sa1,
                                        transpose=True,
                                    )
                                    T.copy(
                                        SB[bpair : bpair + T.ceildiv(rk, 64), col : col + rn],
                                        sb1,
                                        transpose=True,
                                    )
                                if group_axis == 0:
                                    T.copy(A[row:row+rm, kk:kk+rk], a1)
                                    T.copy(B[expert*n+col:expert*n+col+rn, kk:kk+rk], b1)
                                else:
                                    T.copy(A[q:q+rk, row:row+rm], a1, transpose=True)
                                    T.copy(B[q:q+rk, col:col+rn], b1, transpose=True)
                                if fp8 and not cfg.scale_first:
                                    T.copy(
                                        SA[pair : pair + T.ceildiv(rk, 64), row : row + rm],
                                        sa1,
                                        transpose=True,
                                    )
                                    T.copy(
                                        SB[bpair : bpair + T.ceildiv(rk, 64), col : col + rn],
                                        sb1,
                                        transpose=True,
                                    )
                            with T.Stage(cfg.compute_stage if cfg.staged else 0):
                                for sub in T.Pipelined(T.ceildiv(rk, mk), num_stages=2):
                                    sk = sub * mk
                                    nk = T.min(mk, rk - sk)
                                    pk = T.ceildiv(nk, 64) * 64 if fp8 else nk
                                    T.assume(pk > 0)
                                    T.assume(pk <= mk)
                                    T.assume(sk >= 0)
                                    T.assume(sk + pk <= bk)
                                    T.copy(a1[0:rm, sk : sk + pk], a0[0:rm, 0:pk])
                                    if fp8:
                                        # Runtime-axis bounds are opaque to this backend.
                                        # Copy the complete allocated SF row footprint;
                                        # GEMM still consumes only rm rows, so extra rows are unused.
                                        sm = bm
                                        T.assume(sm > 0)
                                        T.assume(sm <= bm)
                                        T.assume(sk // 64 + T.ceildiv(pk, 64) <= bk // 64)
                                        T.copy(sa1[0:sm, sk // 64 : sk // 64 + T.ceildiv(pk, 64)], sa0[0:sm, 0 : T.ceildiv(pk, 64)])
                                    for nb in T.Unroll(bn // mn, explicit=True):
                                        no = nb * mn
                                        if no < rn:
                                            cn = T.min(mn, rn - no)
                                            T.assume(cn > 0)
                                            T.assume(cn <= mn)
                                            T.copy(b1[no : no + cn, sk : sk + pk], b0[nb % 2, 0:cn, 0:pk] if cfg.n_ring else b0[0:cn, 0:pk])
                                            if fp8:
                                                sn = mn
                                                T.assume(sn > 0)
                                                T.assume(sn <= mn)
                                                T.assume(no + sn <= bn)
                                                T.copy(
                                                    sb1[no : no + sn, sk // 64 : sk // 64 + T.ceildiv(pk, 64)],
                                                    sb0[nb % 2, 0:sn, 0 : T.ceildiv(pk, 64)]
                                                    if cfg.n_ring
                                                    else sb0[0:sn, 0 : T.ceildiv(pk, 64)],
                                                )
                                                T.gemm_blockscaled(
                                                    a0[0:rm, 0:pk],
                                                    b0[nb % 2, 0:cn, 0:pk] if cfg.n_ring else b0[0:cn, 0:pk],
                                                    c0[nb, 0:rm, 0:cn],
                                                    sa0[0:rm, 0 : T.ceildiv(pk, 64)],
                                                    sb0[nb % 2, 0:cn, 0 : T.ceildiv(pk, 64)]
                                                    if cfg.n_ring
                                                    else sb0[0:cn, 0 : T.ceildiv(pk, 64)],
                                                    transpose_B=True,
                                                    clear_accum=(kt == 0) & (sub == 0),
                                                    unit_flag_ctrl=T.Select(
                                                        (kt == T.ceildiv(reduction, bk) - 1) & (sub == T.ceildiv(rk, mk) - 1), 3, 2
                                                    ),
                                                )
                                            else:
                                                T.gemm(
                                                    a0[0:rm, 0:pk],
                                                    b0[nb % 2, 0:cn, 0:pk] if cfg.n_ring else b0[0:cn, 0:pk],
                                                    c0[nb, 0:rm, 0:cn],
                                                    transpose_B=True,
                                                    clear_accum=(kt == 0) & (sub == 0),
                                                    unit_flag_ctrl=T.Select(
                                                        (kt == T.ceildiv(reduction, bk) - 1) & (sub == T.ceildiv(rk, mk) - 1), 3, 2
                                                    ),
                                                )
                                            if cfg.stream_output:  # noqa: SIM102 -- static gate before dynamic TileLang condition
                                                if (kt == T.ceildiv(reduction, bk) - 1) & (sub == T.ceildiv(rk, mk) - 1):
                                                    T.copy(
                                                        c0[nb, 0:rm, 0:cn], D[outrow : outrow + rm, col + no : col + no + cn], unit_flag_ctrl=3
                                                    )
                        if not cfg.stream_output:
                            for nb in T.Unroll(bn // mn, explicit=True):
                                no = nb * mn
                                if no < rn:
                                    cn = T.min(mn, rn - no)
                                    T.copy(c0[nb, 0:rm, 0:cn], D[outrow : outrow + rm, col + no : col + no + cn], unit_flag_ctrl=3)
                    if not owner_mode:
                        task_base = task_base + count
                    start = T.ceildiv(end, 256) * 256
            # Drain every submitted asynchronous pipe before scalar kernel exit.
            T.ascend_pipe_barrier("PIPE_ALL")

    return group_gemm


@lru_cache(maxsize=2)
def _compile_for_dtype(dtype):
    import tilelang

    return tilelang.compile(make_kernel(dtype), target="ascend", out_idx=None)


def compiled_kernel(dtype="bfloat16"):
    return _compile_for_dtype(dtype)


import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time


DEPENDENCY = Path(os.environ.get("GROUPSKILL_DEPENDENCY", "/workspace/code/tilelang-mlir-ascend-groupgemm"))
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["TVM_IMPORT_PYTHON_PATH"] = "/workspace/code/tilelang-mlir-ascend-testgemm/3rdparty/tvm/python"
os.environ["LD_LIBRARY_PATH"] = ":".join(
    [
        "/usr/local/Ascend/cann/x86_64-linux/lib64",
        os.environ.get("LD_LIBRARY_PATH", ""),
    ]
)
sys.path.insert(0, str(DEPENDENCY))

# All unique M-grouped geometries in the pinned reference's main generator.
# The original generator randomizes group lengths around expected_m; actual
# row counts are runtime inputs, not an assertion of equal group sizes.
TARGETS = [(128, 1, 4, 4)] + [
    (g, m, n, k) for g, m in [(4, 1), (4, 8192), (8, 4096), (16, 2048)] for n, k in [(6144, 7168), (7168, 3072), (4096, 4096), (4096, 2048)]
]
SELECTED_CASES = [[[0,0,0,1,0,1,1,0,0,0,0,1,1,0,1,0,0,1,0,1,0,1,1,1,0,0,0,1,1,1,1,1,0,0,0,1,0,1,0,1,1,0,0,1,0,1,0,0,1,1,0,0,0,0,0,1,0,0,0,0,0,1,1,0,1,1,1,1,0,1,0,1,0,0,1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,1,1,0,1,1,0,1,0,1,0,0,1,0,0,0,0,1,1,0,0,1,0,1,1,1,0,1,1,1,0,0,0,1,1,1,1,0,0,1],4,4,"m"],[[1557,2597,1820,2344,1526,2403,1526,1905,1601,1861,2201,2451,2206,2150,2625,2447],4096,2048,"m"],[[3966,3233,4501,4392,3842,4659,4734,4938],2048,7168,"k"]]
SMALL = [([256, 256], 64, 128), ([256, 512, 256], 128, 256), ([1792, 1792], 256, 512), ([128, 256], 4, 64)]
TUNE = [SMALL[0], SMALL[1], ([3584, 3584], 512, 1024), SMALL[3], ([1] * 128, 4, 4), ([1, 1, 1, 1], 512, 256)]
# Separate correctness probes; never alter the frozen performance ranking suite.
EDGES = [([0, 1, 0, 257, 0, 129], 132, 196), ([0, 1, 0, 2] * 32, 20, 68)]

LAUNCHER = r"""
#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#define CHECK(x) do{int rc=(x);if(rc){printf("ACL_FAIL %s %d\n",#x,rc);return 2;}}while(0)
static constexpr size_t HOST_IO_CHUNK_BYTES=4*1024*1024;
template<typename T> struct HostBuffer {
 T* p;size_t n;HostBuffer(size_t size,T fill=T{}):n(size){p=(T*)std::malloc(n*sizeof(T));if(!p)std::abort();for(size_t i=0;i<n;i++)p[i]=fill;}
 ~HostBuffer(){std::free(p);} T* data(){return p;} size_t size(){return n;} T& operator[](size_t i){return p[i];}
};
static bool make_path(const char* root,const char* name,char* path,size_t capacity){
 int count=snprintf(path,capacity,"%s/%s",root,name);return count>=0&&size_t(count)<capacity;
}
static bool exact_file_size(const char* root,const char* name,size_t bytes){
 char path[4096];struct stat info;
 if(!make_path(root,name,path,sizeof(path))||stat(path,&info)||!S_ISREG(info.st_mode)||info.st_size<0||uint64_t(info.st_size)!=bytes){
  printf("FILE_SIZE_FAIL %s expected=%zu\n",name,bytes);return false;
 }
 return true;
}
static bool copy_host_chunk(void* dst,const void* src,size_t bytes,aclrtMemcpyKind kind){
 int rc=aclrtMemcpy(dst,bytes,src,bytes,kind);
 if(rc){printf("ACL_FAIL aclrtMemcpy %d\n",rc);return false;}return true;
}
static bool stream_h2d(const char* root,const char* name,void* device,size_t bytes,void* scratch){
 char path[4096];if(!make_path(root,name,path,sizeof(path)))return false;
 FILE* input=fopen(path,"rb");if(!input)return false;
 bool ok=true;
 for(size_t offset=0;offset<bytes;){
  size_t take=bytes-offset;if(take>HOST_IO_CHUNK_BYTES)take=HOST_IO_CHUNK_BYTES;
  if(fread(scratch,1,take,input)!=take){printf("FILE_READ_FAIL %s offset=%zu\n",name,offset);ok=false;break;}
  if(!copy_host_chunk(static_cast<uint8_t*>(device)+offset,scratch,take,ACL_MEMCPY_HOST_TO_DEVICE)){ok=false;break;}
  offset+=take;
 }
 if(ok&&(fgetc(input)!=EOF||ferror(input))){printf("FILE_TRAILING_FAIL %s\n",name);ok=false;}
 if(fclose(input))ok=false;return ok;
}
static bool poison_h2d(void* device,size_t bytes,uint16_t* scratch){
 if(bytes%2)return false;
 for(size_t i=0;i<HOST_IO_CHUNK_BYTES/2;i++)scratch[i]=0x7fc1;
 for(size_t offset=0;offset<bytes;){
  size_t take=bytes-offset;if(take>HOST_IO_CHUNK_BYTES)take=HOST_IO_CHUNK_BYTES;
  if(!copy_host_chunk(static_cast<uint8_t*>(device)+offset,scratch,take,ACL_MEMCPY_HOST_TO_DEVICE))return false;
  offset+=take;
 }
 return true;
}
// Returns the existing native error classes: IO10/16, mismatch3, guard4, success0.
static int stream_output_check(const char* root,void* device,size_t count,size_t guard){
 HostBuffer<uint16_t> output(HOST_IO_CHUNK_BYTES/2),expected(HOST_IO_CHUNK_BYTES/2);
 char outpath[4096],expectedpath[4096];
 if(!make_path(root,"output.bin",outpath,sizeof(outpath))||!make_path(root,"expected.bin",expectedpath,sizeof(expectedpath)))return 16;
 FILE* reference=fopen(expectedpath,"rb");if(!reference)return 10;
 FILE* raw=fopen(outpath,"wb");if(!raw){fclose(reference);return 16;}
 size_t bad=0;int result=0;
 for(size_t offset=0;offset<count;){
  size_t take=count-offset;if(take>HOST_IO_CHUNK_BYTES/2)take=HOST_IO_CHUNK_BYTES/2;
  if(!copy_host_chunk(output.data(),static_cast<uint16_t*>(device)+guard+offset,take*2,ACL_MEMCPY_DEVICE_TO_HOST)){result=2;break;}
  if(fwrite(output.data(),2,take,raw)!=take){printf("FILE_WRITE_FAIL output.bin\n");result=16;break;}
  if(fread(expected.data(),2,take,reference)!=take){printf("FILE_READ_FAIL expected.bin offset=%zu\n",offset*2);result=10;break;}
  for(size_t i=0;i<take;i++)if(output[i]!=expected[i]){
   if(bad<5)printf("MISMATCH %zu got=%04x expected=%04x\n",offset+i,output[i],expected[i]);bad++;
  }
  offset+=take;
 }
 if(!result&&(fgetc(reference)!=EOF||ferror(reference))){printf("FILE_TRAILING_FAIL expected.bin\n");result=10;}
 if(fclose(reference)&&!result)result=10;
 if(fclose(raw)&&!result)result=16;
 if(result)return result;
 for(size_t side=0;side<2;side++){
  size_t offset=side?guard+count:0;
  if(!copy_host_chunk(output.data(),static_cast<uint16_t*>(device)+offset,guard*2,ACL_MEMCPY_DEVICE_TO_HOST))return 2;
  for(size_t i=0;i<guard;i++)if(output[i]!=0x7fc1){printf("GUARD_FAIL\n");return 4;}
 }
 printf("NUMERICAL_RESULT values=%zu bad=%zu guard=pass\n",count,bad);fflush(stdout);
 return bad?3:0;
}
static bool product(size_t x,size_t y,size_t* result){
 if(y&&x>SIZE_MAX/y)return false;*result=x*y;return true;
}
int main(int argc,char**argv){
 if(argc!=7)return 9;
 const char*root=argv[1];int shape_m=atoi(argv[2]),shape_n=atoi(argv[3]),shape_k=atoi(argv[4]),num_groups=atoi(argv[5]),group_axis=atoi(argv[6]);
 if(shape_m<=0||shape_n<=0||shape_k<=0||num_groups<=0||(group_axis!=0&&group_axis!=1))return 9;
 int m=shape_m,k=shape_k;
 int64_t a_rows=group_axis?shape_k:shape_m,a_cols=group_axis?shape_m:shape_k,b_rows=group_axis?shape_k:int64_t(num_groups)*shape_n,b_cols=group_axis?shape_n:shape_k,d_rows=group_axis?int64_t(num_groups)*shape_m:shape_m,sa_rows=(int64_t(shape_k)+63)/64,sa_cols=shape_m,sb_rows=group_axis?sa_rows:int64_t(num_groups)*sa_rows;
 const int guard=256;size_t na,nb,nc,sa,sb,total_output_bytes;
 if(!product(size_t(shape_m),shape_k,&na)||!product(na,INPUT_BYTES,&na)||!product(size_t(b_rows),b_cols,&nb)||!product(nb,INPUT_BYTES,&nb)||!product(size_t(d_rows),shape_n,&nc)||nc>SIZE_MAX/2-guard*2||!product(size_t(sa_rows),shape_m,&sa)||!product(sa,2,&sa)||!product(size_t(sb_rows),shape_n,&sb)||!product(sb,2,&sb))return 9;
 total_output_bytes=(nc+guard*2)*2;
 // Size checks inspect metadata only; expected.bin is not opened/read until after synchronization.
 if(!exact_file_size(root,"a.bin",na)||!exact_file_size(root,"b.bin",nb)||!exact_file_size(root,"layout.bin",size_t(num_groups)*4)||!exact_file_size(root,"expected.bin",nc*2)||!exact_file_size(root,"valid.bin",size_t(d_rows)))return 10;
 if(INPUT_BYTES==1&&(!exact_file_size(root,"sfa.bin",sa)||!exact_file_size(root,"sfb.bin",sb)))return 11;
 CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));
 const char* actual_soc=aclrtGetSocName();printf("RUNTIME_SOC=%s\n",actual_soc?actual_soc:"null");
 if(!actual_soc||strcmp(actual_soc,"Ascend950PR_9579"))return 14;
 CHECK(aclrtSetDeviceResLimit(0,ACL_RT_DEV_RES_CUBE_CORE,28));uint32_t cores=0;
 CHECK(aclrtGetDeviceResLimit(0,ACL_RT_DEV_RES_CUBE_CORE,&cores));printf("CUBE_RESOURCE_LIMIT=%u\n",cores);if(cores!=28)return 15;
 aclrtStream stream;CHECK(aclrtCreateStream(&stream));
 void *da,*db,*dd,*dl,*dsa,*dsb;
 {
  HostBuffer<uint16_t> scratch(HOST_IO_CHUNK_BYTES/2);
  auto allocfile=[&](void**p,const char* name,size_t bytes){return aclrtMalloc(p,bytes,ACL_MEM_MALLOC_HUGE_FIRST)||!stream_h2d(root,name,*p,bytes,scratch.data());};
  if(allocfile(&da,"a.bin",na)||allocfile(&db,"b.bin",nb)||aclrtMalloc(&dd,total_output_bytes,ACL_MEM_MALLOC_HUGE_FIRST)||!poison_h2d(dd,total_output_bytes,scratch.data())||allocfile(&dl,"layout.bin",size_t(num_groups)*4))return 12;
  if(INPUT_BYTES==1&&(allocfile(&dsa,"sfa.bin",sa)||allocfile(&dsb,"sfb.bin",sb)))return 13;
 } // Release prelaunch scratch: no input/expected/output tensor is retained during the model.
 // Scalar names below exactly match the generated runtime ABI.
 int64_t a_outer_stride=shape_k,b_outer_stride=shape_k,b_group_stride=int64_t(shape_n)*shape_k,d_outer_stride=shape_n;
 int64_t sfa_outer_stride=shape_m,sfb_outer_stride=shape_n,sfb_group_stride=int64_t((shape_k+63)/64)*shape_n;
 int effective_k=shape_k;
 KERNEL<<<28,nullptr,stream>>>(ARGUMENTS);
 CHECK(aclrtSynchronizeStream(stream));
 int check_result=stream_output_check(root,dd,nc,guard);
 CHECK(aclrtFree(da));CHECK(aclrtFree(db));CHECK(aclrtFree(dd));CHECK(aclrtFree(dl));if(INPUT_BYTES==1){CHECK(aclrtFree(dsa));CHECK(aclrtFree(dsb));}
 CHECK(aclrtDestroyStream(stream));CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
 if(check_result)return check_result;printf("NUMERICAL_PASS\n");return 0;
}
"""


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


ACTIVE_PROCESS = None


def terminate_active(signum, _frame):
    # The overall container timeout also owns the current separate process
    # group; terminating only the Python parent could leave a simulator alive.
    if ACTIVE_PROCESS is not None and ACTIVE_PROCESS.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(ACTIVE_PROCESS.pid, signal.SIGKILL)
    raise SystemExit(128 + signum)


def execute(argv, cwd, log, timeout):
    global ACTIVE_PROCESS
    started = time.monotonic()
    with open(log, "w") as stream:
        proc = subprocess.Popen(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        ACTIVE_PROCESS = proc
        Path(str(log) + ".job.json").write_text(json.dumps({"pid": proc.pid, "pgid": proc.pid, "argv": argv, "state": "running"}))
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            rc = 124
        finally:
            ACTIVE_PROCESS = None
    receipt = {
        "argv": argv,
        "exit_code": rc,
        "host_wall_seconds": time.monotonic() - started,
        "process_stopped": proc.poll() is not None,
        "log": str(log),
    }
    Path(str(log) + ".receipt.json").write_text(json.dumps(receipt, indent=2))
    if rc:
        print(Path(log).read_text()[-3500:], flush=True)
        raise RuntimeError(f"command failed {rc}: {argv[0]}")
    return receipt


def validate_frozen_case(root, dtype, group_axis=None):
    """Validate raw-file ABI before compiler imports or native launch preparation.

    Raw files have no self-describing dtype. Legacy metadata therefore needs
    exact operand byte counts plus the presence/absence of both scale files.
    Nothing accepts a longer file's prefix as an input tensor.
    """
    import struct

    root = Path(root)
    if dtype not in ("bf16", "fp8"):
        raise ValueError("one input directory requires exactly --dtype bf16 or --dtype fp8; both is ambiguous")
    try:
        case = json.loads((root / "case.json").read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("input directory requires readable case.json") from exc
    if not isinstance(case, dict):
        raise ValueError("case.json must be an object")

    def integer(name, alternate=None):
        value = case.get(name, case.get(alternate) if alternate else None)
        if not isinstance(value, int) or isinstance(value, bool) or not 0 < value <= 2147483647:
            raise ValueError(f"{name} must be a positive int32 dimension")
        if alternate and alternate in case and case[alternate] != value:
            raise ValueError(f"conflicting {name}/{alternate}")
        return value

    raw_axis = case.get("group_axis")
    axis = {"m": "m", "M": "m", "k": "k", "K": "k", 0: "m", 1: "k"}.get(raw_axis) if isinstance(raw_axis, (str, int)) and not isinstance(raw_axis, bool) else None
    if raw_axis is not None and axis is None:
        raise ValueError("case.json group_axis must identify M or K")
    hints = [a for field, a in (("rows", "m"), ("ks", "k")) if field in case]
    if len(hints) > 1 or (hints and axis is not None and hints[0] != axis):
        raise ValueError("conflicting group_axis/rows/ks metadata")
    axis = axis or (hints[0] if hints else None)
    if axis is None:
        raise ValueError("cannot infer grouping axis; provide case.json group_axis or rows/ks")
    if group_axis is not None and group_axis != axis:
        raise ValueError("explicit --group-axis conflicts with case.json")
    m, n = integer("m"), integer("n")
    k = integer("k_storage", "k") if axis == "k" else integer("k")
    sizes = case.get("rows" if axis == "m" else "ks", case.get("sizes"))
    if not isinstance(sizes, list) or not sizes or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in sizes):
        raise ValueError("group sizes must be a nonempty list of nonnegative integers")
    groups = len(sizes)
    for name in ("groups", "g"):
        if name in case and (not isinstance(case[name], int) or isinstance(case[name], bool) or case[name] != groups):
            raise ValueError(f"{name} disagrees with group sizes")
    if axis == "k" and any(v == 0 for v in sizes):
        raise ValueError("this candidate requires positive K-group reductions")
    padded = [(v+255)//256*256 for v in sizes]
    if sum(padded) != (m if axis == "m" else k):
        raise ValueError("group storage dimension disagrees with 256-aligned group sizes")
    a_elements = m*k
    b_elements = groups*n*k if axis == "m" else k*n
    output_rows = m if axis == "m" else groups*m
    if groups*n > 2147483647 and axis == "m" or output_rows > 2147483647:
        raise ValueError("physical B/D row dimension exceeds int32 ABI")

    def size(name):
        path = root / name
        if not path.is_file():
            raise ValueError(f"missing required input file: {name}")
        return path.stat().st_size

    a_bytes, b_bytes = size("a.bin"), size("b.bin")
    scales = ((root / "sfa.bin").is_file(), (root / "sfb.bin").is_file())
    if a_bytes == a_elements*2 and b_bytes == b_elements*2 and scales == (False, False):
        stored_dtype = "bf16"
    elif a_bytes == a_elements and b_bytes == b_elements and scales == (True, True):
        stored_dtype = "fp8"
    else:
        raise ValueError("operand byte sizes/SF presence do not identify an exact supported input dtype")
    aliases = {"bf16":"bf16", "bfloat16":"bf16", "fp8":"fp8", "float8_e4m3fn":"fp8"}
    for name in ("dtype", "input_dtype", "a_dtype", "b_dtype"):
        if name in case and (aliases.get(case[name]) if isinstance(case[name], str) else None) != stored_dtype:
            raise ValueError(f"{name} metadata conflicts with stored input dtype")
    if dtype != stored_dtype:
        raise ValueError("explicit --dtype conflicts with stored input dtype")
    for name in ("output_dtype", "expected_dtype"):
        if name in case and aliases.get(case[name]) != "bf16":
            raise ValueError(f"{name} must be BF16")
    for name, supported in (("layout_dtype", ("int32",)), ("valid_dtype", ("uint8",)),
                            ("scale_dtype", ("int16", "uint16"))):
        if name in case and case[name] not in supported:
            raise ValueError(f"unsupported {name}")
    expected_sizes = {"a.bin":a_elements*(1 if dtype == "fp8" else 2),
                      "b.bin":b_elements*(1 if dtype == "fp8" else 2),
                      "layout.bin":groups*4, "valid.bin":output_rows,
                      "expected.bin":output_rows*n*2}
    if dtype == "fp8":
        pairs = (k+63)//64
        if pairs*(groups if axis == "m" else 1) > 2147483647:
            raise ValueError("physical SB row dimension exceeds int32 ABI")
        expected_sizes.update({"sfa.bin":pairs*m*2,
                               "sfb.bin":pairs*n*2*(groups if axis == "m" else 1)})
    identities = case.get("file_identity", {})
    if not isinstance(identities, dict):
        raise ValueError("file_identity must be an object")
    for name, byte_count in expected_sizes.items():
        if size(name) != byte_count:
            raise ValueError(f"{name} must contain exactly {byte_count} bytes")
        declared = identities.get(name)
        if declared is not None:
            if not isinstance(declared, dict) or declared.get("bytes", byte_count) != byte_count:
                raise ValueError(f"{name} declared byte count conflicts with ABI")
            if "dtype" in declared:
                expected_dtype = (dtype if name in ("a.bin", "b.bin") else
                                  "bf16" if name == "expected.bin" else
                                  "int32" if name == "layout.bin" else
                                  "uint8" if name == "valid.bin" else "packed_scale")
                value = declared["dtype"]
                normalized = (aliases.get(value) if isinstance(value, str) else None) if expected_dtype in ("bf16", "fp8") else value
                if expected_dtype == "packed_scale":
                    if value not in ("int16", "uint16"):
                        raise ValueError(f"{name} declared dtype conflicts with packed scale ABI")
                elif normalized != expected_dtype:
                    raise ValueError(f"{name} declared dtype conflicts with ABI")
            if "sha256" in declared and declared["sha256"] != sha(root / name):
                raise ValueError(f"{name} frozen SHA256 mismatch")
    ends = [v[0] for v in struct.iter_unpack("<i", (root / "layout.bin").read_bytes())]
    start = 0
    for length, padding, end in zip(sizes, padded, ends):
        if end != start+length:
            raise ValueError("layout.bin int32 endpoints disagree with group sizes")
        start += padding
    valid = (root / "valid.bin").read_bytes()
    if axis == "k":
        valid_expected = bytes([1])*output_rows
    else:
        valid_expected = b"".join(bytes([1])*r + bytes(p-r) for r,p in zip(sizes,padded))
    if valid != valid_expected:
        raise ValueError("valid.bin uint8 mask disagrees with group storage")
    case.update(group_axis=axis, dtype=stored_dtype, m=m, n=n, k=k, groups=groups)
    case["rows" if axis == "m" else "ks"] = sizes
    return case


def _bounded_cpu_case(root, axis, sizes, m, n, k, fp8, *, draw_chunk=262144,
                      row_chunk=128, col_chunk=512, red_chunk=1024, _verify_case=None):
    """Finite signed-eighth dataset oracle only; never a device runtime fallback.

    Derived from frozen a18a643a bounded-input-helper.py. Int64 PCG64 draws,
    stored encodings/scales and exact FP32 reductions preserve the old main's
    bytes. NumPy is imported only when CPU preparation/audit is requested.
    """
    import math
    import mmap
    import struct
    import numpy as np

    def check_m_padding(expected, sizes, padded, width):
        offset = 0
        for size, pad in zip(sizes, padded):
            for row in range(offset + size, offset + pad, row_chunk):
                for col in range(0, width, col_chunk):
                    block = expected[row:min(row + row_chunk, offset + pad),
                                     col:min(col + col_chunk, width)]
                    if np.any(block != 0):
                        raise AssertionError("stored M padding reference must be +0 bits")
            offset += pad

    EIGHTHS_E4 = np.array([0xB8,0xB6,0xB4,0xB2,0xB0,0xAC,0xA8,0xA0,
                          0,0x20,0x28,0x2C,0x30,0x32,0x34,0x36,0x38],np.uint8)

    def scalar_e4(value):
        sign = -1 if value & 128 else 1
        exponent, fraction = (value >> 3) & 15, value & 7
        if exponent == 15 and fraction == 7:
            return float('nan')
        return sign * math.ldexp(fraction if exponent == 0 else fraction + 8,
                                -9 if exponent == 0 else exponent - 10)

    E4_DECODE = np.array([scalar_e4(i) for i in range(256)],np.float32)

    def rounded_bf16(value):
        bits = struct.unpack('<I',struct.pack('<f',value))[0]
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 65535

    def encode_bf16(values):
        bits = np.asarray(values,dtype=np.float32).view(np.uint32)
        return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16).astype('<u2')

    def decode(raw, fp8):
        if fp8:
            return E4_DECODE[raw]
        return (np.asarray(raw,dtype=np.uint32) << 16).view(np.float32)

    def sha(path):
        digest=hashlib.sha256()
        with Path(path).open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):
                digest.update(block)
        return digest.hexdigest()

    def release(mapping, flush=False):
        """Leave file cache reclaimable; do not accumulate touched mmap pages in RSS."""
        if mapping is None:
            return
        if flush:
            mapping.flush()
        if hasattr(mapping._mmap,'madvise') and hasattr(mmap,'MADV_DONTNEED'):
            mapping._mmap.madvise(mmap.MADV_DONTNEED)

    def newmap(path, dtype, shape):
        # New/truncated files provide zeros without allocating a full-sized zeros array.
        return np.memmap(path,mode='w+',dtype=dtype,shape=shape)

    def random_file(path, shape, rng, fp8, draw_chunk):
        count=math.prod(shape)
        with Path(path).open('wb') as f:
            for start in range(0,count,draw_chunk):
                draws=rng.integers(-8,9,min(draw_chunk,count-start))
                # The int64 RNG call and order exactly match the original contiguous call.
                raw=EIGHTHS_E4[draws+8] if fp8 else encode_bf16(draws.astype(np.float32)/8)
                f.write(memoryview(raw))
        return np.memmap(path,mode='r+',dtype=np.uint8 if fp8 else '<u2',shape=shape)

    def pack_scales(path, groups, pairs, width, actual_k32, col_chunk, grouped):
        shape=(groups,pairs,width) if grouped else (pairs,width)
        result=newmap(path,'<u2',shape)
        for group in range(groups):
            for pair in range(pairs):
                for c in range(0,width,col_chunk):
                    columns=np.arange(c,min(c+col_chunk,width),dtype=np.int32)
                    low=(2*pair+columns+(group if grouped else 0))%3-1
                    high=(2*pair+1+columns+(group if grouped else 0))%3-1
                    if 2*pair+1>=actual_k32:
                        high=np.zeros_like(high)  # Original M pack appends exponent0.
                    packed=((low+127)|((high+127)<<8)).astype('<u2')
                    if grouped:
                        result[group,pair,c:c+len(columns)]=packed
                    else:
                        result[pair,c:c+len(columns)]=packed
                release(result,True)
        return result

    def exponents(scale, k_indices, out_indices, group=None):
        pairs=k_indices//64
        words=(scale[pairs[:,None],out_indices[None,:]] if group is None else
               scale[group,pairs[:,None],out_indices[None,:]])
        shift=((k_indices//32)%2*8).astype(np.uint16)
        return ((words >> shift[:,None]) & 255).astype(np.int16)-127

    def oracle(root, axis, sizes, padded, m,n,k,fp8,a,b,sa,sb,row_chunk,col_chunk,red_chunk):
        g=len(sizes)
        out=newmap(root/'expected.bin','<u2',(m,n) if axis=='m' else (g,m,n))
        offset=0
        for group,(size,pad) in enumerate(zip(sizes,padded)):
            rows=size if axis=='m' else m
            reduction=k if axis=='m' else size
            for r in range(0,rows,row_chunk):
                ri=np.arange(r,min(r+row_chunk,rows))
                for c in range(0,n,col_chunk):
                    ci=np.arange(c,min(c+col_chunk,n))
                    accum=np.zeros((len(ri),len(ci)),np.float32)
                    for q in range(0,reduction,red_chunk):
                        qi=np.arange(q,min(q+red_chunk,reduction))
                        if axis=='m':
                            av=decode(a[offset+r:offset+r+len(ri),q:q+len(qi)],fp8)
                            bv=decode(b[group,c:c+len(ci),q:q+len(qi)],fp8)
                            if fp8:
                                np.ldexp(av,exponents(sa,qi,offset+ri).T,out=av)
                                np.ldexp(bv,exponents(sb,qi,ci,group).T,out=bv)
                            partial=av@bv.T
                        else:
                            absolute=offset+qi
                            av=decode(a[offset+q:offset+q+len(qi),r:r+len(ri)],fp8)
                            bv=decode(b[offset+q:offset+q+len(qi),c:c+len(ci)],fp8)
                            if fp8:
                                np.ldexp(av,exponents(sa,absolute,ri),out=av)
                                np.ldexp(bv,exponents(sb,absolute,ci),out=bv)
                            partial=av.T@bv
                        # Signed eighths/scales: every product is integer/256, and
                        # absolute partial sums <=1024*reduction<2**24 integer units.
                        # All products, partials and additions are exact FP32.
                        accum+=partial
                    if axis=='m':
                        out[offset+r:offset+r+len(ri),c:c+len(ci)]=encode_bf16(accum)
                    else:
                        out[group,r:r+len(ri),c:c+len(ci)]=encode_bf16(accum)
                for mapping in (a,b,sa,sb):
                    release(mapping)
                release(out,True)
            offset+=pad
        release(out,True)
        return out

    def audit(root,axis,sizes,padded,m,n,k,fp8,a,b,sa,sb,expected):
        """Scalar IEEE decode directly from mmap raw bytes, no vector decoder reuse."""
        assert scalar_e4(0x38)==1 and scalar_e4(0xB8)==-1 and scalar_e4(1)==2**-9
        assert scalar_e4(0x7E)==448 and math.isnan(scalar_e4(0x7F))
        assert rounded_bf16(1+1/256)==0x3F80 and rounded_bf16(1+3/256)==0x3F82
        def value(raw):
            return (scalar_e4(int(raw)) if fp8 else
                    struct.unpack('<f',struct.pack('<I',int(raw)<<16))[0])
        def exponent(scale, q, pos, group=None):
            word=int(scale[q//64,pos] if group is None else scale[group,q//64,pos])
            return ((word>>((q//32%2)*8))&255)-127
        entries=[]
        offset=0
        for group,(size,pad) in enumerate(zip(sizes,padded)):
            rows=size if axis=='m' else m
            reduction=k if axis=='m' else size
            if rows:
                for r,c in sorted({(0,0),(rows-1,n-1)}):
                    total=0.0
                    for q in range(reduction):
                        if axis=='m':
                            av,bv=value(a[offset+r,q]),value(b[group,c,q])
                            if fp8:
                                av=math.ldexp(av,exponent(sa,q,offset+r))
                                bv=math.ldexp(bv,exponent(sb,q,c,group))
                        else:
                            av,bv=value(a[offset+q,r]),value(b[offset+q,c])
                            if fp8:
                                av=math.ldexp(av,exponent(sa,offset+q,r))
                                bv=math.ldexp(bv,exponent(sb,offset+q,c))
                        total+=av*bv
                    bits=int(expected[offset+r,c] if axis=='m' else expected[group,r,c])
                    assert rounded_bf16(total)==bits,(group,r,c,total,bits)
                    entries.append({'group':group,'row':r,'col':c,'bf16_bits':bits})
            offset+=pad
        report={'scalar_entries':len(entries),'stored_inputs_decoded':True,'pass':True,'entries':entries}
        (root/'reference-audit.json').write_text(json.dumps(report,indent=2))
        for mapping in (a,b,sa,sb,expected):
            release(mapping)

    def prepare_bounded(root,axis,sizes,m,n,k,fp8,*,draw_chunk=262144,row_chunk=128,
                        col_chunk=512,red_chunk=1024):
        sizes=list(map(int,sizes));root=Path(root)
        if axis not in ('m','k') or not sizes or min(sizes)<0 or min(m,n,k)<1:
            raise ValueError('Nonempty nonnegative group sizes and positive dimensions required')
        if min(draw_chunk,row_chunk,col_chunk,red_chunk)<1 or draw_chunk%2:
            raise ValueError('Positive chunks required; draw_chunk must be even')
        reduction=k if axis=='m' else max(sizes)
        if reduction*1024>=2**24:
            raise ValueError('Exact FP32 eighth/scale proof requires reduction<16384; refusing wider contract')
        padded=[(r+255)//256*256 for r in sizes];storage=sum(padded);g=len(sizes)
        if not storage:
            raise ValueError('All-empty storage not in original memmap contract')
        root.mkdir(exist_ok=False)
        if axis=='m':
            m=storage
        seed=20261127 if axis=='m' else 20261128
        rng=np.random.default_rng(seed)
        a=random_file(root/'a.bin',(m,k) if axis=='m' else (storage,m),rng,fp8,draw_chunk)
        b=random_file(root/'b.bin',(g,n,k) if axis=='m' else (storage,n),rng,fp8,draw_chunk)
        valid=newmap(root/'valid.bin','u1',(m,) if axis=='m' else (g*m,))
        if axis=='k':
            valid[:]=1
        ends=[];offset=0
        for size,pad in zip(sizes,padded):
            ends.append(offset+size)
            if axis=='m':
                valid[offset:offset+size]=1
            # Chunk padding writes too: a huge padded-row width never needs a full temporary.
            for r in range(offset+size,offset+pad,row_chunk):
                a[r:min(r+row_chunk,offset+pad)]=0
                if axis=='k':
                    b[r:min(r+row_chunk,offset+pad)]=0
                release(a,True);release(b,True)
            offset+=pad
        release(a,True);release(b,True);release(valid,True)
        np.array(ends,dtype='<i4').tofile(root/'layout.bin')
        sa=sb=None
        if fp8:
            k32=(k+31)//32 if axis=='m' else storage//32
            pairs=(k32+1)//2
            sa=pack_scales(root/'sfa.bin',1,pairs,m,k32,col_chunk,False)
            sb=pack_scales(root/'sfb.bin',g if axis=='m' else 1,pairs,n,k32,col_chunk,axis=='m')
        expected=oracle(root,axis,sizes,padded,m,n,k,fp8,a,b,sa,sb,row_chunk,col_chunk,red_chunk)
        check_m_padding(expected, sizes, padded, n) if axis == "m" else None
        audit(root,axis,sizes,padded,m,n,k,fp8,a,b,sa,sb,expected)
        if axis=='m':
            record={'rows':sizes,'m':m,'n':n,'k':k,'groups':g,'useful_flops':2*sum(sizes)*n*k,
                    'padded_rows':m-sum(sizes),'seed':seed,
                    'data_distribution':'signed eighths in [-1,1]; FP8 K32 scales in {0.5,1,2}'}
        else:
            record={'ks':sizes,'m':m,'n':n,'k_storage':storage,'groups':g,
                    'useful_flops':2*sum(sizes)*m*n,'seed':seed}
        record['file_identity']={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)}
                                 for p in sorted(root.glob('*.bin'))}
        (root/'case.json').write_text(json.dumps(record,indent=2))
        budget={'draw_chunk':draw_chunk,'row_chunk':row_chunk,'col_chunk':col_chunk,
                'red_chunk':red_chunk,'rng_heap_bound_bytes':24*draw_chunk,
                'oracle_array_conservative_bound_bytes':32*(row_chunk+col_chunk)*red_chunk+16*row_chunk*col_chunk,
                'numpy_version':np.__version__,'mmap_dontneed':hasattr(mmap,'MADV_DONTNEED'),
                'scope':'array working set only; BLAS/runtime workspace and reclaimable filesystem cache excluded',
                'exact_fp32_proof':f'products integer/256; abs sum integer units <=1024*{reduction}<2**24',
                'cpu_only':True,'device_imports':False}
        (root/'preparation-budget.json').write_text(json.dumps(budget,indent=2))
        return record


    sizes = list(sizes)
    if axis == "k" and any(size <= 0 for size in sizes):
        raise ValueError("positive K-group reductions are required by this kernel")
    if _verify_case is None:
        record = prepare_bounded(root, axis, sizes, m, n, k, fp8,
                                 draw_chunk=draw_chunk, row_chunk=row_chunk,
                                 col_chunk=col_chunk, red_chunk=red_chunk)
        record["group_axis"] = axis
        if axis == "k":
            record["k"] = record["k_storage"]
        root = Path(root)
        (root / "case.json").write_text(json.dumps(record, indent=2))
        budget = json.loads((root / "preparation-budget.json").read_text())
        budget["source_pattern_sha256"] = "a18a643afe3696e25e16630db936f92d164477a61a105309bba5c8a37feec888"
        budget["old_main_rng_and_stored_byte_contract"] = True
        (root / "preparation-budget.json").write_text(json.dumps(budget, indent=2))
        return record

    # Re-audit existing immutable data through bounded maps and streaming hashes.
    # Never regenerate expected bytes or mask corrupt inputs/outputs.
    root = Path(root)
    contract = validate_frozen_case(root, "fp8" if fp8 else "bf16", axis)
    identities = _verify_case.get("file_identity")
    if not isinstance(identities, dict) or not identities:
        raise ValueError("stream audit requires frozen file identities")
    required = {"a.bin", "b.bin", "layout.bin", "valid.bin", "expected.bin"}
    if fp8:
        required.update(("sfa.bin", "sfb.bin"))
    if not required <= identities.keys():
        raise ValueError("stream audit requires every stored input/reference identity")
    for name in sorted(required):
        frozen = identities[name]
        if (root / name).stat().st_size != frozen["bytes"] or sha(root / name) != frozen["sha256"]:
            raise AssertionError("stream audit frozen bytes changed: " + name)
    m, n, k = contract["m"], contract["n"], contract["k"]
    sizes = contract["rows" if axis == "m" else "ks"]
    padded = [(size + 255) // 256 * 256 for size in sizes]
    storage = sum(padded)
    g = len(sizes)
    raw_dtype = np.uint8 if fp8 else "<u2"
    a = np.memmap(root / "a.bin", mode="r", dtype=raw_dtype,
                  shape=(m, k) if axis == "m" else (storage, m))
    b = np.memmap(root / "b.bin", mode="r", dtype=raw_dtype,
                  shape=(g, n, k) if axis == "m" else (storage, n))
    sa = sb = None
    if fp8:
        pairs = (k + 63) // 64
        sa = np.memmap(root / "sfa.bin", mode="r", dtype="<u2", shape=(pairs, m))
        sb = np.memmap(root / "sfb.bin", mode="r", dtype="<u2",
                       shape=(g, pairs, n) if axis == "m" else (pairs, n))
    expected = np.memmap(root / "expected.bin", mode="r", dtype="<u2",
                         shape=(m, n) if axis == "m" else (g, m, n))
    if axis == "m":
        check_m_padding(expected, sizes, padded, n)
    audit(root, axis, sizes, padded, m, n, k, fp8, a, b, sa, sb, expected)
    report = json.loads((root / "reference-audit.json").read_text())
    report.update(streaming_frozen_file_hashes_verified=True,
                  all_stored_M_padding_bits_zero=axis == "m",
                  scalar_scope="first/last useful entry per nonempty group; not full scalar reduction of every output")
    (root / "reference-audit.json").write_text(json.dumps(report, indent=2))
    return report


def prepare_case(root, rows, n, k, fp8, **chunks):
    return _bounded_cpu_case(root, "m", rows, 1, n, k, fp8, **chunks)


def prepare_k_case(root, ks, m, n, fp8, **chunks):
    return _bounded_cpu_case(root, "k", ks, m, n, 1, fp8, **chunks)


def verify_reference_files(root, case, fp8):
    """Bounded file/hash/padding audit plus independent scalar IEEE checks."""
    axis = case.get("group_axis", "k" if "ks" in case else "m")
    sizes = case["rows" if axis == "m" else "ks"]
    return _bounded_cpu_case(root, axis, sizes, case["m"], case["n"],
                             case.get("k_storage", case.get("k")), fp8,
                             _verify_case=case)


def cpu_suite_cases(suite, case_limit=4, group_axis="m"):
    """One source of truth for suite selection and CLI index bounds."""
    if suite == "small":
        return list(SMALL[:case_limit])
    if suite == "tune":
        return list(TUNE)
    if suite == "edges":
        return list(EDGES)
    if suite == "targets":
        return [([m] * g, n, k) for g, m, n, k in TARGETS]
    if suite == "selected":
        return list(SELECTED_CASES)
    if suite == "unified":
        return ([([0, 1, 0, 257, 3], 20, 68), ([129, 257], 132, 196)]
                if group_axis == "m" else
                [([1, 33, 65], 20, 17), ([257, 1], 132, 129)])
    raise ValueError("unknown CPU test suite")


def capture_metrics(directory, useful_flops, fp8=False):
    traces = list(Path(directory).glob("OPPROF_*/simulator/trace.json"))
    if len(traces) != 1:
        raise RuntimeError("one complete native capture is required")
    data = json.loads(traces[0].read_text())
    events = [e for e in data["traceEvents"] if e.get("ph") == "X" and str(e.get("pid", "")).startswith("core")]
    physical = sorted({e["pid"] for e in events})
    if len(physical) != 28:
        raise RuntimeError(f"9579 capture must cover 28 physical cores, got {physical}")
    visible = []
    cube = []
    executed_flops = 0
    for event in events:
        detail = event.get("args", {}).get("detail", {})
        if isinstance(detail, str):
            detail = json.loads(detail)
        if not detail.get("is_duration_excluded", 0):
            visible.append(event)
        if "MMAD" in event.get("name", ""):
            executed_flops += 2 * int(detail["m"]) * int(detail["n"]) * int(detail["k"])
            cube.append(event)
    start = min(e["ts"] for e in visible)
    end = max(e["ts"] + e.get("dur", 0) for e in visible)
    # Native Chrome trace ts/dur are microseconds, regardless displayTimeUnit.
    # Verified against 4-cycle MOV duration=4/1650 us and original CSV ticks.
    us = end - start
    if us <= 0 or not cube:
        raise RuntimeError("empty/invalid complete-kernel span")

    def union(intervals):
        total = 0.0
        right = -float("inf")
        for a, b in sorted(intervals):
            total += max(0.0, b - max(a, right))
            right = max(right, b)
        return total

    mac_active = sum(union([(e["ts"], e["ts"] + e.get("dur", 0)) for e in cube if e["pid"] == p]) for p in physical)
    return {
        "trace": str(traces[0]),
        "soc_version": "Ascend950PR_9579",
        "physical_cores": physical,
        "launched_core_count": len(physical),
        "cube_active_core_count": len({e["pid"] for e in cube}),
        "frequency_ghz": 1.65,
        "kernel_span_us": us,
        "kernel_span_cycles": round(us * 1650),
        "useful_flops": useful_flops,
        "executed_mmad_flops": executed_flops,
        "mmad_work_scope": "logical_instruction_arguments_with_explicit_padding; internal_granularity_not_counted",
        "useful_tflops": useful_flops / us / 1e6,
        "mmad_count": len(cube),
        "nominal_cube_peak_tflops": 756 if fp8 else 378,
        "nominal_model_mfu": useful_flops / us / 1e6 / (756 if fp8 else 378),
        "peak_source": "https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=14",
        "peak_checked_date": "2026-11-27",
        "mean_mmad_interval_coverage": mac_active / (28 * us),
        "interval_scope": "union of native MMAD spans; not an independently verified hardware busy counter",
        "kind": "native_simulator_instruction_span_not_real_device",
        "synthetic_anchor_count": 0,
    }


def run_in_docker():
    """One-file WSL entry point; preserve exact source and copy results home."""
    import shlex

    source = Path(__file__).resolve()
    identity = sha(source)[:12]
    remote = "/workspace/projects/groupskill-01a21c54/standalone-9579"
    remote_source = f"{remote}/groupskill-{identity}.py"
    arguments = [v for v in sys.argv[1:] if v != "--docker"]
    if "--output" in arguments:
        index = arguments.index("--output")
        tag = Path(arguments[index + 1]).name
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
            raise ValueError("output basename must be a simple unique run ID")
        arguments[index + 1] = f"{remote}/{tag}"
    else:
        tag = f"s-{time.time_ns()}"
        arguments += ["--output", f"{remote}/{tag}"]
    project = next((p for p in source.parents if (p / "project.json").is_file()), source.parent)
    destination = project / "runs" / "standalone-9579" / tag
    destination.parent.mkdir(parents=True, exist_ok=True)
    receipt = destination.parent / f"{tag}.request.json"
    if receipt.exists() or destination.exists():
        raise ValueError("run ID already exists; inspect it rather than overwrite")
    subprocess.run(["docker", "exec", "zcc", "mkdir", "-p", remote], check=True)
    subprocess.run(["docker", "cp", str(source), "zcc:" + remote_source], check=True)
    copied = subprocess.check_output(["docker", "exec", "zcc", "sha256sum", remote_source], text=True).split()[0]
    assert copied == sha(source)
    shell = "source /usr/local/Ascend/cann/set_env.sh >/dev/null 2>&1; exec " + shlex.join(["python", remote_source, *arguments])
    command = ["docker", "exec", "zcc", "bash", "-lc", shell]
    request = {"source_sha256": sha(source), "argv": command, "state": "submitted", "submitted_unix": time.time()}
    receipt.write_text(json.dumps(request, indent=2))
    with receipt.with_suffix(".log").open("w") as log:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        request["pid"] = proc.pid
        receipt.write_text(json.dumps(request, indent=2))
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        rc = proc.wait()
    request.update(exit_code=rc, state="returned", elapsed_seconds=time.time() - request["submitted_unix"])
    receipt.write_text(json.dumps(request, indent=2))
    copy = subprocess.run(["docker", "cp", "zcc:" + remote + "/" + tag, str(destination)])
    request["copy_exit_code"] = copy.returncode
    receipt.write_text(json.dumps(request, indent=2))
    raise SystemExit(rc)


def main():
    signal.signal(signal.SIGTERM, terminate_active)
    signal.signal(signal.SIGINT, terminate_active)
    if "--docker" in sys.argv:
        return run_in_docker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", action="store_true", help="From WSL, execute this exact file in the existing zcc container")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--variant",
        choices=[
            "base",
            "pipe",
            "wide",
            "large",
            "large_deep",
            "scale_first",
            "large_short",
            "lookahead",
            "rect",
            "rect_stream",
            "k128",
            "k512",
            "deep",
            "reuse",
            "group",
            "mad",
            "group_mad",
            "reuse_bring",
            "reuse_stream",
            "stream_deep",
            "stream_group",
            "deep_group",
            "selected",
        ],
        default="selected",
    )
    parser.add_argument("--dtype", choices=["bf16", "fp8", "both"], default="both")
    parser.add_argument("--list-targets", action="store_true")
    parser.add_argument("--case-limit", type=int, default=4, help="Number of small-suite cases; does not trim tune or targets")
    parser.add_argument("--timeout", type=int, default=0, help="Optional caller timeout seconds; zero means no per-job cap")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--input-case-dir", type=Path, help="Consume frozen .bin files and case.json without regeneration")
    parser.add_argument("--group-axis", choices=["m", "k"], default=None, help="Infer frozen-input axis from metadata; explicit conflicts are errors")
    parser.add_argument("--native-launch-only", action="store_true", help="Run native binary directly; exclusive simulator slot required")
    parser.add_argument("--compile-only", action="store_true", help="Prepare both static binaries without launching the simulator")
    parser.add_argument("--lower-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--soc-version", choices=["Ascend950PR_9579"], default="Ascend950PR_9579")
    parser.add_argument("--suite", choices=["small", "tune", "targets", "edges", "unified", "selected"], default="tune")
    parser.add_argument("--target-index", type=int, help="Run one original geometry; compilation stays shape-independent")
    parser.add_argument("--case-index", type=int, help="Repeat one suite case; test input selection only, never a kernel/cache key")
    parser.add_argument("--reuse-from", type=Path, help="Reuse identical candidate ASC/native build; runtime is revalidated")
    args = parser.parse_args()
    if args.input_case_dir:
        try:
            input_contract = validate_frozen_case(args.input_case_dir, args.dtype, args.group_axis)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        args.group_axis = input_contract["group_axis"]
    else:
        args.group_axis = args.group_axis or "m"
    if args.group_axis == "k" and args.suite not in ("unified", "selected") and not args.input_case_dir:
        parser.error("K grouping requires unified/selected suite or frozen input directory")
    if not 1 <= args.case_limit <= len(SMALL):
        parser.error("--case-limit must be within 1..4; zero-case success is forbidden")
    if args.timeout < 0:
        parser.error("--timeout must be nonnegative")
    args.timeout = args.timeout or None
    if args.target_index is not None and not 0 <= args.target_index < len(TARGETS):
        parser.error("--target-index must be within 0..16")
    if args.target_index is not None and args.suite != "targets":
        parser.error("--target-index requires --suite targets")
    if args.target_index is not None and args.case_index is not None:
        parser.error("use only one case selection option")
    suite_length = len(cpu_suite_cases(args.suite, args.case_limit, args.group_axis))
    if args.case_index is not None and not 0 <= args.case_index < suite_length:
        parser.error("--case-index is outside the selected suite")
    if args.list_targets:
        print(json.dumps(TARGETS, indent=2))
        return
    if args.output is None:
        args.output = Path.cwd() / f"groupskill-{time.time_ns()}"
    if args.lower_worker:
        if args.dtype == "both":
            parser.error("lower-worker requires exactly one dtype")
        os.environ["TILELANG_CACHE_DIR"] = str(args.output.parent / "cache")
        import tilelang

        program = make_kernel("float8_e4m3fn" if args.dtype == "fp8" else "bfloat16", args.variant)
        (args.output / "input.tir").write_text(program.script())
        source = tilelang.lower(program, target="ascend", enable_device_compile=False).kernel_source
        (args.output / "kernel.asc").write_text(source)
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    os.environ["TILELANG_CACHE_DIR"] = str(root / "cache")
    import tilelang

    module_path = Path(__file__).resolve()
    module = sys.modules[__name__]
    summary = {
        "kind": "simulator_only",
        "variant": args.variant,
        "suite": args.suite,
        "source_sha256": sha(module_path),
        "dependency": str(DEPENDENCY),
        "dtypes": [],
    }
    summary["python"] = sys.version
    summary["tilelang_import"] = tilelang.__file__
    summary["soc_version"] = args.soc_version
    dependency_files = [DEPENDENCY / "build/lib/libtilelang.so"]
    summary["implementation_dependencies"] = [{"path": str(p), "sha256": sha(p)} for p in dependency_files]
    (root / "candidate.py").write_bytes(module_path.read_bytes())
    (root / "driver.py").write_bytes(Path(__file__).read_bytes())
    for tag in ["bf16", "fp8"] if args.dtype == "both" else [args.dtype]:
        fp8 = tag == "fp8"
        dtype = "float8_e4m3fn" if fp8 else "bfloat16"
        directory = root / tag
        directory.mkdir()
        record = {"dtype": dtype, "configuration": asdict(module.configuration(dtype, args.variant)), "cases": []}
        summary["dtypes"].append(record)
        try:
            reuse = args.reuse_from / tag if args.reuse_from else None
            if reuse and (reuse / "launch").exists():
                previous = json.loads((args.reuse_from / "summary.json").read_text())
                assert previous["implementation_dependencies"] == summary["implementation_dependencies"], (
                    "reuse requires matching native compiler identity"
                )
                record["reuse_variant_label"] = previous["variant"]
                current_program = module.make_kernel(dtype, args.variant)
                assert current_program.script() == (reuse / "input.tir").read_text(), "reuse requires exact device IR"
                source = (reuse / "kernel.asc").read_text()
                (directory / "input.tir").write_bytes((reuse / "input.tir").read_bytes())
            else:
                record["lowering"] = execute(
                    [
                        sys.executable,
                        str(module_path),
                        "--lower-worker",
                        "--dtype",
                        tag,
                        "--variant",
                        args.variant,
                        "--output",
                        str(directory),
                    ],
                    directory,
                    directory / "lower.log",
                    args.timeout,
                )
                source = (directory / "kernel.asc").read_text()
            (directory / "kernel.asc").write_text(source)
            signatures = re.findall(r"void (\w+)\(([^)]*)\)\s*\{", source)
            name, params = [s for s in signatures if "Group" in s[1]][-1]
            params = [p.strip().split()[-1].lstrip("*") for p in params.split(",")]
            ptrs = {
                "A": "(INPUT_TYPE*)da",
                "B": "(INPUT_TYPE*)db",
                "D": "(bfloat16_t*)dd+guard",
                "Group": "(int32_t*)dl",
                "SA": "(int16_t*)dsa",
                "SB": "(int16_t*)dsb",
            }
            unknown = set(params) - set(ptrs) - {"shape_m", "shape_n", "shape_k", "num_groups", "m", "k", "group_axis", "a_rows", "a_cols", "b_rows", "b_cols", "d_rows", "sa_rows", "sa_cols", "sb_rows"}
            if unknown:
                raise RuntimeError(f"unexpected generated ABI parameters: {unknown}")
            arguments = ", ".join(ptrs.get(p, p) for p in params)
            defines = f"\n#define INPUT_BYTES {1 if fp8 else 2}\n#define INPUT_TYPE {'fp8_e4_t' if fp8 else 'bfloat16_t'}\n#define KERNEL {name}\n#define ARGUMENTS {arguments}\n"
            (directory / "abi.json").write_text(json.dumps({"kernel": name, "parameters": params}, indent=2))
            (directory / "launch.asc").write_text(source + defines + LAUNCHER)
            command = [
                "bisheng",
                "launch.asc",
                "-o",
                "launch",
                "--npu-arch=dav-3510",
                "--run-mode=sim",
                "-O2",
                "-g",
                "-std=c++20",
                "-mllvm",
                "-cce-aicore-dcpreload-args=false",
                "-I" + str(DEPENDENCY / "src"),
                "-lruntime_camodel",
                "-lnpu_drv_camodel",
                "-lascendcl",
                "-lprofapi",
                "-lunified_dlog",
                "-lmmpa",
                "-lascend_dump",
                "-lc_sec",
                "-lerror_manager",
                "-lnpu_drv",
                "-lm",
            ]
            if reuse and (reuse / "launch").exists():
                assert (directory / "launch.asc").read_bytes() == (reuse / "launch.asc").read_bytes(), (
                    "reuse requires exact native launcher"
                )
                shutil.copy2(reuse / "launch", directory / "launch")
                record["reused_build"] = {"path": str(reuse), "original_binary_sha256": sha(reuse / "launch")}
            else:
                record["build"] = execute(command, directory, directory / "build.log", args.timeout)
            record["runtime_patch"] = execute(
                ["patchelf", "--set-rpath", "/usr/local/Ascend/cann/tools/simulator/dav_3510/camodel", str(directory / "launch")],
                directory,
                directory / "rpath.log",
                10,
            )
            binary = directory / "launch"
            record["binary_sha256"] = sha(binary)
            if args.compile_only:
                record["validation"] = "compile_only_not_numerically_validated"
                (root / "summary.json").write_text(json.dumps(summary, indent=2))
                print(tag, "COMPILE_ONLY_PASS", flush=True)
                continue
            suite = cpu_suite_cases(args.suite, args.case_limit, args.group_axis)
            if args.input_case_dir:
                suite = [([1], 1, 1)]
            elif args.target_index is not None:
                suite = [suite[args.target_index]]
            elif args.case_index is not None:
                suite = [suite[args.case_index]]
            for i, item in enumerate(suite):
                rows, n, k = item[:3]
                case_axis = item[3] if len(item) == 4 else args.group_axis
                case_dir = directory / f"case{i}"
                if args.input_case_dir:
                    case_dir.mkdir(exist_ok=False)
                    allowed_inputs = ("a.bin", "b.bin", "layout.bin", "valid.bin", "expected.bin",
                                      "sfa.bin", "sfb.bin", "case.json", "reference-audit.json")
                    copied_inputs = {}
                    for filename in allowed_inputs:
                        original = args.input_case_dir / filename
                        if original.is_file():
                            copied = case_dir / filename
                            shutil.copy2(original, copied)
                            assert sha(copied) == sha(original), f"frozen input copy mismatch: {filename}"
                            copied_inputs[filename] = {"sha256": sha(copied), "bytes": copied.stat().st_size}
                    (case_dir / "frozen-input-copy.json").write_text(json.dumps(copied_inputs, indent=2))
                    case = validate_frozen_case(case_dir, tag, args.group_axis)
                    case_axis = case["group_axis"]
                    n = case["n"]
                    k = case.get("k_storage", case.get("k"))
                    rows = case.get("ks", case.get("rows", case.get("sizes")))
                    if not (case_dir / "valid.bin").exists():
                        (case_dir / "valid.bin").write_bytes(bytes([1]) * (case["m"]*case["groups"] if case_axis == "k" else case["m"]))
                else:
                    case = prepare_case(case_dir, rows, n, k, fp8) if case_axis == "m" else prepare_k_case(case_dir, rows, k, n, fp8)
                    k = case["k"]
                case["suite"] = args.suite
                case["suite_index"] = (
                    args.target_index if args.target_index is not None else args.case_index if args.case_index is not None else i
                )
                (case_dir / "case.json").write_text(json.dumps(case, indent=2))
                command = [str(binary), str(case_dir), str(case["m"]), str(n), str(k), str(len(rows)), str(int(case_axis == "k"))]
                command = command if args.native_launch_only else [
                    "msopprof",
                    "simulator",
                    "--soc-version",
                    args.soc_version,
                    "--kernel-name",
                    name,
                    "--launch-count",
                    "1",
                    "--aic-metrics",
                    "PipeUtilization",
                    "--timeout",
                    str(max(1, (args.timeout + 59) // 60)) if args.timeout else "2880",
                    "--output",
                    str(case_dir / "capture"),
                    *command,
                ]
                # A fresh output is mandatory even if the profiler CLI returns0.
                (case_dir / "output.bin").unlink(missing_ok=True)
                case["execution"] = execute(command, case_dir, case_dir / "numerical.log", (args.timeout + 60) if args.timeout else None)
                expected_output_bytes = case["m"] * n * 2 * (case["groups"] if case_axis == "k" else 1)
                assert (case_dir / "output.bin").is_file(), "native child produced no fresh raw output"
                assert (case_dir / "output.bin").stat().st_size == expected_output_bytes
                case["correctness_pass"] = "NUMERICAL_PASS" in (case_dir / "numerical.log").read_text()
                assert case["correctness_pass"]
                assert "RUNTIME_SOC=Ascend950PR_9579" in (case_dir / "numerical.log").read_text()
                assert "CUBE_RESOURCE_LIMIT=28" in (case_dir / "numerical.log").read_text()
                assert sha(binary) == record["binary_sha256"]
                case["binary_sha256"] = sha(binary)
                record["cases"].append(case)
                (root / "summary.json").write_text(json.dumps(summary, indent=2))
                print(tag, "PASS", rows, n, k, flush=True)
            for i, case in enumerate(record["cases"]):
                if args.native_launch_only:
                    continue
                case["metrics"] = capture_metrics(directory / f"case{i}" / "capture", case["useful_flops"], fp8)
                print(tag, "SIMULATED_CYCLES", i, case["metrics"]["kernel_span_cycles"], flush=True)
            if args.profile:
                case = record["cases"][min(2, len(record["cases"]) - 1)]
                i = record["cases"].index(case)
                case_dir = directory / f"case{i}"
                command = [
                    "msopprof",
                    "simulator",
                    "--soc-version",
                    args.soc_version,
                    "--kernel-name",
                    name,
                    "--launch-count",
                    "1",
                    "--aic-metrics",
                    "PipeUtilization,ResourceConflictRatio",
                    "--dump",
                    "true",
                    "--timeout",
                    str(max(1, (args.timeout + 59) // 60)) if args.timeout else "2880",
                    "--output",
                    str(directory / "profile"),
                    str(binary),
                    str(case_dir),
                    str(case["m"]),
                    str(case["n"]),
                    str(case["k"]),
                    str(case["groups"]),
                    str(int(case_axis == "k")),
                ]
                (case_dir / "output.bin").unlink(missing_ok=True)
                record["profile"] = execute(command, directory, directory / "profile.log", (args.timeout + 60) if args.timeout else None)
                assert (case_dir / "output.bin").is_file(), "profile child produced no fresh raw output"
                assert "NUMERICAL_PASS" in (directory / "profile.log").read_text()
                record["profile_metrics"] = capture_metrics(directory / "profile", case["useful_flops"], fp8)
        except Exception as exc:
            record["error"] = repr(exc)
            (root / "summary.json").write_text(json.dumps(summary, indent=2))
            raise
        (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("GROUPSKILL_COMPILE_ONLY_PASS" if args.compile_only else "GROUPSKILL_PASS", flush=True)


if __name__ == "__main__":
    main()
