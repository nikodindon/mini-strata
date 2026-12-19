// Linux-only, standalone Qwen4 35B resident weight probe.
// No forward pass, no conversion, no disk-backed steady-state weights.
// Build CPU plan: g++ -std=c++17 -O2 -Iinclude tools/qwen4_resident_probe.cpp -o /tmp/q4-plan
// Build CUDA probe: nvcc -std=c++17 -O2 -DSTRATA_Q4_RESIDENT_CUDA -Iinclude -x cu tools/qwen4_resident_probe.cpp -o /tmp/q4-load
#include "strata/artifact/gguf_reader.hpp"
#include <array>
#include <cerrno>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <sys/resource.h>
#ifdef STRATA_Q4_RESIDENT_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t chunk = 8 * MiB;
enum Role : unsigned { PLE, EXPERT, DENSE, SKIP, NROLE };
constexpr const char* labels[] = {"PLE_RAM", "EXPERT_RAM", "DENSE_VRAM", "MTP_SKIPPED"};

struct Entry {
    std::string name;
    uint64_t file, bytes, offset;
    Role role;
    std::array<uint8_t, 16> first{}, last{};
};
struct Plan {
    std::vector<Entry> entries;
    std::array<uint64_t, NROLE> payload{}, arena{}, count{};
};

uint64_t align256(uint64_t n) {
    if (n > UINT64_MAX - 255) throw std::runtime_error("arena size overflow");
    return (n + 255) & ~uint64_t(255);
}
Role role_of(const std::string& n) {
    if (n.rfind("blk.40.", 0) == 0) return SKIP;
    if (n == "per_layer_token_embd.weight") return PLE;
    if (n.rfind("blk.", 0) == 0) {
        auto end = n.find('.', 4);
        if (end != std::string::npos) {
            const auto part = n.substr(end + 1);
            if (part == "ffn_gate_exps.weight" || part == "ffn_up_exps.weight" ||
                part == "ffn_down_exps.weight") return EXPERT;
        }
    }
    return DENSE;
}
Plan plan(const strata::GgufFile& g) {
    const auto* arch = g.get("general.architecture");
    const auto* layers = g.get("qwen4exp.block_count");
    const auto* split = g.get("split.count");
    const auto* ple = g.find("per_layer_token_embd.weight");
    if (!arch || arch->s != "qwen4exp" || !layers || layers->u != 41 ||
        (split && split->u > 1) || g.tensors().size() != 912 ||
        !ple || ple->type != 20 || ple->shape != std::vector<uint64_t>{128, 160003584})
        throw std::runtime_error("not the audited single-file Qwen4 35B layout");
    for (unsigned l=0; l<40; ++l)
        for (auto part : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
            if (!g.find("blk." + std::to_string(l) + "." + part))
                throw std::runtime_error("missing trunk expert tensor");
    Plan p;
    std::set<std::string> names;
    for (const auto& t : g.tensors()) {
        const auto n = strata::tensor_payload_bytes(t);
        const auto payload = g.file_size() - g.data_start();
        if (!names.insert(t.name).second || !n || t.offset % g.alignment() ||
            t.offset > payload || n > payload-t.offset)
            throw std::runtime_error("invalid tensor extent: " + t.name);
        auto r = role_of(t.name);
        p.entries.push_back({t.name, g.data_start()+t.offset, n, 0, r});
    }
    std::sort(p.entries.begin(), p.entries.end(), [](const Entry& a,const Entry& b){return a.file<b.file;});
    uint64_t end = g.data_start();
    for (auto& e : p.entries) {
        if (e.file < end) throw std::runtime_error("overlapping tensor: " + e.name);
        end = e.file+e.bytes;
        auto r = e.role;
        if (e.bytes > UINT64_MAX-p.payload[r]) throw std::runtime_error("payload overflow");
        p.payload[r] += e.bytes; ++p.count[r];
        if (r != SKIP) {
            e.offset = align256(p.arena[r]);
            if (e.bytes > UINT64_MAX-e.offset) throw std::runtime_error("arena overflow");
            p.arena[r] = e.offset+e.bytes;
        }
    }
    if (p.count[PLE] != 1 || p.count[EXPERT] != 120 || p.count[SKIP] != 30)
        throw std::runtime_error("unexpected role counts; recheck model layout");
    return p;
}

[[maybe_unused]] uint64_t mem_available() {
    std::ifstream in("/proc/meminfo");
    for (std::string line; std::getline(in,line);)
        if (line.rfind("MemAvailable:",0)==0) return std::stoull(line.substr(13))*1024;
    throw std::runtime_error("MemAvailable unavailable");
}
[[maybe_unused]] void telemetry(const char* label) {
    std::cout << "==== " << label << " ====\n";
    for (auto file : {"/proc/self/status", "/proc/self/io", "/proc/meminfo"}) {
        std::ifstream in(file);
        for (std::string line; std::getline(in,line);)
            for (auto key : {"VmRSS:", "VmSwap:", "VmHWM:", "read_bytes:", "rchar:", "MemAvailable:", "SwapFree:"})
                if (line.rfind(key,0)==0) std::cout << line << '\n';
    }
    rusage r{};
    if (getrusage(RUSAGE_SELF,&r)==0)
        std::cout << "major_faults=" << r.ru_majflt << " minor_faults=" << r.ru_minflt << '\n';
    std::cout << std::flush;
}
struct FD {
    int fd=-1;
    explicit FD(const std::string& path) {
        fd=::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if(fd<0) throw std::runtime_error("open: "+std::string(std::strerror(errno)));
    }
    ~FD(){if(fd>=0) ::close(fd);}
    FD(const FD&)=delete;
};
void read_exact(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    while (n) {
        const size_t want = static_cast<size_t>(std::min(n,chunk));
        auto got=::pread(fd,dst,want,static_cast<off_t>(off));
        if(got<0 && errno==EINTR) continue;
        if(got<=0) throw std::runtime_error("pread failed/short at "+std::to_string(off));
        dst+=got; off+=got; n-=got;
    }
}

struct HostArena {
    uint8_t* p=nullptr;
    uint64_t size=0;
    explicit HostArena(uint64_t n):size(n) {
        if (!n) return;
        auto a=::mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(a==MAP_FAILED) throw std::runtime_error("anonymous host allocation failed");
        p=static_cast<uint8_t*>(a);
    }
    ~HostArena(){if(p) ::munmap(p,size);}
    HostArena(const HostArena&)=delete;
    void residency(const char* label) const {
        if(!size) return;
        const auto page=static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
        const auto pages=(size+page-1)/page;
        std::vector<unsigned char> status(pages);
        if(::mincore(p,size,status.data())!=0) throw std::runtime_error("mincore failed");
        uint64_t resident=0;
        for(auto v:status) resident+=v&1;
        std::cout<<label<<" resident_pages="<<resident<<"/"<<pages<<" ("<<100.0*resident/pages<<"%)\n";
        // mincore observes current residency only, not future reclamation.
    }
};

#ifdef STRATA_Q4_RESIDENT_CUDA
void cuda_check(cudaError_t e, const char* action) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(e));
}
struct GPUArena {
    uint8_t* p=nullptr;
    explicit GPUArena(uint64_t n) {if(n) cuda_check(cudaMalloc(reinterpret_cast<void**>(&p),n),"cudaMalloc");}
    ~GPUArena(){if(p) cudaFree(p);}
    GPUArena(const GPUArena&)=delete;
};
void gpu_info(const char* phase) {
    size_t f=0,t=0;
    cuda_check(cudaMemGetInfo(&f,&t),"cudaMemGetInfo");
    std::cout<<"CUDA "<<phase<<" free="<<f/MiB<<" MiB total="<<t/MiB<<" MiB\n";
}
#endif

void self_test() {
    // Exercise bounded pread, anonymous ownership and short-read rejection.
    std::unique_ptr<FILE, int(*)(FILE*)> f(std::tmpfile(), std::fclose);
    if (!f) throw std::runtime_error("tmpfile failed");
    std::vector<uint8_t> expected(chunk+17);
    for (size_t i=0;i<expected.size();++i) expected[i]=uint8_t(i*13+7);
    if (std::fwrite(expected.data(),1,expected.size(),f.get())!=expected.size() ||
        std::fflush(f.get())!=0) throw std::runtime_error("fixture write failed");
    HostArena a(expected.size());
    read_exact(::fileno(f.get()),a.p,a.size,0);
    if (std::memcmp(a.p,expected.data(),expected.size()))
        throw std::runtime_error("fixture mismatch");
    bool rejected=false;
    try {read_exact(::fileno(f.get()),a.p,1,a.size);}
    catch(const std::runtime_error&) {rejected=true;}
    if(!rejected) throw std::runtime_error("EOF not rejected");
    if(role_of("blk.40.ffn_gate_exps.weight")!=SKIP ||
       role_of("blk.0.ffn_gate_exps.weight")!=EXPERT ||
       role_of("blk.0.ffn_gate_shexp.weight")!=DENSE ||
       role_of("per_layer_token_embd.weight")!=PLE)
        throw std::runtime_error("role classification failed");
    a.residency("FIXTURE");
    std::cout<<"RESIDENT HOST SELF-TEST: PASS\n";
}

void print_plan(const Plan& p) {
    for(unsigned r=0;r<NROLE;++r)
        std::cout<<labels[r]<<" tensors="<<p.count[r]<<" payload="<<p.payload[r]
                 <<" bytes ("<<double(p.payload[r])/MiB<<" MiB) arena="<<p.arena[r]<<'\n';
    std::cout<<"host payload+alignment="<<(p.arena[PLE]+p.arena[EXPERT])/MiB<<" MiB"
             <<" gpu payload+alignment="<<p.arena[DENSE]/MiB<<" MiB\n"<<std::flush;
}
#ifdef STRATA_Q4_RESIDENT_CUDA
void load(const std::string& path, Plan& p, uint64_t ram_margin, uint64_t gpu_margin) {
    cuda_check(cudaSetDevice(0),"cudaSetDevice");
    size_t free=0,total=0;
    cuda_check(cudaMemGetInfo(&free,&total),"cudaMemGetInfo");
    auto host=p.arena[PLE]+p.arena[EXPERT]+chunk;
    auto avail=mem_available();
    if(avail < host || avail-host < ram_margin)
        throw std::runtime_error("insufficient MemAvailable for host arenas and reserve");
    if(free < p.arena[DENSE] || free-p.arena[DENSE] < gpu_margin)
        throw std::runtime_error("insufficient VRAM for dense arena and reserve");
    telemetry("BEFORE"); gpu_info("before");
    HostArena ple(p.arena[PLE]), expert(p.arena[EXPERT]);
    GPUArena gpu(p.arena[DENSE]);
    std::vector<uint8_t> stage(chunk);
    auto start=std::chrono::steady_clock::now();
    uint64_t copied=0, next=1024*MiB;
    {
        FD file(path);
        for(auto& e:p.entries) {
            if(e.role==SKIP) continue;
            const size_t sample=std::min<uint64_t>(16,e.bytes);
            if(e.role==DENSE) {
                for(uint64_t pos=0;pos<e.bytes;) {
                    auto n=std::min(chunk,e.bytes-pos);
                    read_exact(file.fd,stage.data(),n,e.file+pos);
                    cuda_check(cudaMemcpy(gpu.p+e.offset+pos,stage.data(),n,cudaMemcpyHostToDevice),"H2D");
                    if(pos==0) std::memcpy(e.first.data(),stage.data(),sample);
                    // All target tensors are multiples of quant blocks, but the
                    // last chunk may be shorter than a sample. Read exact tail separately below.
                    pos+=n;
                }
                read_exact(file.fd,e.last.data(),sample,e.file+e.bytes-sample);
            } else {
                auto* dst=(e.role==PLE?ple.p:expert.p)+e.offset;
                read_exact(file.fd,dst,e.bytes,e.file);
                // Expected samples independently read from the source.
                read_exact(file.fd,e.first.data(),sample,e.file);
                read_exact(file.fd,e.last.data(),sample,e.file+e.bytes-sample);
            }
            copied+=e.bytes;
            if(copied>=next) {
                std::cout<<"LOAD "<<copied/MiB<<" MiB\n"<<std::flush;
                next=(copied/(1024*MiB)+1)*1024*MiB;
                if(mem_available()<ram_margin) throw std::runtime_error("host reserve breached while loading");
            }
        }
    } // No open model file during the resident checks.
    cuda_check(cudaDeviceSynchronize(),"sync");
    const double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<"LOADED "<<copied<<" bytes in "<<sec<<" s\n";
    telemetry("AFTER_LOAD"); gpu_info("after");
    ple.residency("PLE");expert.residency("EXPERT");
    for(auto& e:p.entries) {
        if(e.role==SKIP) continue;
        std::array<uint8_t,16> a{},b{};
        size_t n=std::min<uint64_t>(16,e.bytes);
        if(e.role==DENSE) {
            cuda_check(cudaMemcpy(a.data(),gpu.p+e.offset,n,cudaMemcpyDeviceToHost),"D2H first");
            cuda_check(cudaMemcpy(b.data(),gpu.p+e.offset+e.bytes-n,n,cudaMemcpyDeviceToHost),"D2H last");
        } else {
            auto* src=(e.role==PLE?ple.p:expert.p)+e.offset;
            std::memcpy(a.data(),src,n); std::memcpy(b.data(),src+e.bytes-n,n);
        }
        if(a!=e.first || b!=e.last) throw std::runtime_error("resident sample mismatch: "+e.name);
    }
    telemetry("AFTER_VERIFY");
    std::cout<<"RESIDENT WEIGHT SAMPLE CHECK: PASS (not full-payload or inference validation)\n";
}
#endif
} // namespace

int main(int argc,char** argv) {
    try {
        if(argc==2 && std::string(argv[1])=="--self-test") {self_test();return 0;}
        if(argc!=3 || (std::string(argv[2])!="--plan" && std::string(argv[2])!="--load")) {
            std::cerr<<"usage: "<<argv[0]<<" MODEL --plan|--load (or --self-test)\n"; return 2;
        }
        Plan p;
        {
            strata::GgufFile g(argv[1]);
            p=plan(g);
        } // Unmap model before allocating any resident weights.
        print_plan(p);
        if(std::string(argv[2])=="--plan") return 0;
#ifdef STRATA_Q4_RESIDENT_CUDA
        load(argv[1],p,2048*MiB,768*MiB);
        return 0;
#else
        throw std::runtime_error("--load needs STRATA_Q4_RESIDENT_CUDA");
#endif
    } catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<'\n'; return 1;}
}
