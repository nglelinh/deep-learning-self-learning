# Shared IT & Mathematics SVG Block Library (`public/blocks/`)

Bộ **110 block SVG phẳng sáng** thống nhất phong cách *Inside-the-Computer* dùng chung cho toàn bộ hệ sinh thái khóa học tự học (IT, Kiến trúc Máy tính, Tính toán Song song, Khoa học Máy tính, AI, Bảo mật, Giải tích, Đại số tuyến tính, Xác suất, Tô-pô và Tối ưu hóa).

## Cấu trúc

- `svg/<id>.svg` — 110 file SVG độc lập, nhẹ (< 2 KB/file), sắc nét ở mọi độ phóng đại.
- `sprites.svg` — Sprite sheet hợp nhất chứa toàn bộ `<symbol id="blk-<id>">`.
- `blocks.js` — Helper JS `window.CourseBlocks.place(svg, id, x, y, w, h, opts)` (có alias `window.HWBlocks`) để ghép nhanh block vào bất kỳ canvas SVG hay trang `/explore/` nào.
- `index.html` — Trang catalog tương tác cho phép tìm kiếm, lọc theo 10 lĩnh vực và copy nhanh snippet (`<img>`, `<use>`, `JS`).

## Danh mục 110 blocks theo 10 lĩnh vực

| Lĩnh vực | Danh sách ID |
|---|---|
| **Phần cứng Tính toán (Compute)** | `cpu`, `gpu`, `alu`, `control-unit`, `registers`, `tensor-core`, `npu-tpu`, `fpga`, `pipeline-stages`, `simd-vector`, `branch-predictor`, `mmu-tlb` |
| **Bộ nhớ & Lưu trữ (Memory)** | `ram`, `cache`, `hbm`, `ssd`, `hdd`, `rom-bios`, `virtual-memory`, `memory-hierarchy`, `filesystem-inode`, `swap-page`, `dma-controller`, `tape-archive` |
| **Bo mạch & Hệ thống (System)** | `motherboard`, `chassis`, `psu`, `cooling-fan`, `io-ports`, `bus-pcie`, `clock-oscillator`, `os-kernel`, `process-thread`, `scheduler-queue`, `mutex-semaphore`, `compiler-pipeline` |
| **Ngoại vi (Peripherals I/O)** | `monitor`, `keyboard`, `mouse`, `webcam`, `speaker`, `mic`, `printer`, `gamepad`, `joystick`, `usb-hub`, `sensor-iot`, `vr-headset` |
| **Mạng, Cloud & Phân tán (Network & Cloud)** | `server-node`, `network-switch`, `cluster-rack`, `cloud-network`, `database`, `api-gateway`, `container-pod`, `load-balancer`, `router`, `firewall`, `message-queue`, `cdn-edge` |
| **Khoa học Máy tính & Bảo mật (CS & Security)** | `binary-tree`, `graph-network`, `hash-table`, `stack-queue`, `linked-list`, `lock-crypto`, `key-pair`, `automata-fsm`, `heap-priority`, `merkle-chain` |
| **Trí tuệ Nhân tạo & Học sâu (AI & Deep Learning)** | `neural-net`, `transformer-block`, `attention-matrix`, `cnn-conv`, `diffusion-denoise`, `rl-agent-env`, `embedding-vector`, `rag-pipeline`, `loss-landscape`, `dropout-pruning` |
| **Giải tích & Phương trình Vi phân (Calculus & ODE/PDE)** | `limit-eps-delta`, `derivative-tangent`, `integral-riemann`, `taylor-series`, `vector-field`, `stokes-boundary`, `fourier-wave`, `ode-phase-plane`, `pde-heat-wave`, `complex-plane` |
| **Đại số, Tô-pô & Tối ưu (Algebra, Topology & Opt)** | `matrix-grid`, `vector-space`, `eigen-transform`, `venn-sets`, `manifold-torus`, `optimization-valley`, `svd-decompose`, `inner-product`, `convex-hull`, `modular-clock` |
| **Xác suất, Thống kê & Bayes (Probability & Statistics)** | `bell-curve`, `bayes-update`, `markov-chain`, `monte-carlo`, `gaussian-process`, `regression-fit`, `confusion-matrix`, `entropy-kl`, `box-plot`, `hypothesis-test` |

## Cách dùng nhanh

1. **Trong bài giảng Markdown / Jekyll**:
   ```html
   <img src="{{ '/public/blocks/svg/cpu.svg' | relative_url }}" alt="CPU" width="140">
   ```
2. **Trong SVG sprite (`<use>`)**:
   ```xml
   <use href="../public/blocks/sprites.svg#blk-integral-riemann" x="120" y="80" width="160" height="140" />
   ```
3. **Trong trang `/explore/` hoặc ứng dụng JS tương tác**:
   ```html
   <script src="../public/blocks/blocks.js"></script>
   <script>
     CourseBlocks.place(svg, "neural-net", 100, 120, 180, 140, {
       label: "Mạng Nơ-ron", zoomable: true, onClick: () => go("neural-net")
     });
   </script>
   ```

## Tái sinh hoặc mở rộng thêm block mới

Thêm mục mới vào danh sách `BLOCKS` trong `scripts/build_blocks.py` và chạy:

```bash
python3 scripts/build_blocks.py
```
