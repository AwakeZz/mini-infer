# Stage 4: 使用 Nsight Systems (nsys) 抓取开关 CUDA Graph 前后的时间线，直观对比 CPU Launch Gap
#
# 生成的 .nsys-rep 文件可直接用 Nsight Systems GUI 打开，放大单步 Decode 区间观察：
#   - eager_decode.nsys-rep : 每个 token 之间存在大量分散的 CUDA API Launch Gap
#   - graph_decode.nsys-rep : 整步 Decode 合并为单次 cudaGraphLaunch，GPU 流水线紧密排满

$PY = "G:\venvs\triton\Scripts\python.exe"
$BENCH = "$PSScriptRoot\bench_e2e.py"
$OUT_DIR = "$PSScriptRoot\profiles"
New-Item -ItemType Directory -Force -Path $OUT_DIR | Out-Null

# 自动定位 nsys.exe（即使当前终端未刷新 PATH 也能直接运行）
$NSYS = Get-Command nsys -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $NSYS) {
    $NSYS = Get-ChildItem "C:\Program Files\NVIDIA Corporation\Nsight Systems*\target-windows-x64\nsys.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $NSYS) {
    Write-Error "未找到 nsys.exe，请先安装 NVIDIA Nsight Systems。"
    exit 1
}
Write-Host "Using nsys: $NSYS"

# 注意：Windows 下不支持 Linux 专用的 osrt 追踪；关闭 --sample 和 --cpuctxsw 可免管理员权限运行
Write-Host "=== [1/2] 抓取 Eager 模式 (Stage 2+3, 无 CUDA Graph) ==="
& $NSYS profile `
  --trace=cuda,nvtx `
  --sample=none `
  --cpuctxsw=none `
  --cuda-graph-trace=node `
  --force-overwrite=true `
  -o "$OUT_DIR\eager_decode" `
  $PY $BENCH --stages stage2_3 --prompt-len 128 --gen-len 64 --warmup 1 --repeat 1
if ($LASTEXITCODE -ne 0) { Write-Error "Eager 抓取失败 (exit=$LASTEXITCODE)"; exit $LASTEXITCODE }

Write-Host "=== [2/2] 抓取 CUDA Graph 模式 (Stage 4) ==="
& $NSYS profile `
  --trace=cuda,nvtx `
  --sample=none `
  --cpuctxsw=none `
  --cuda-graph-trace=node `
  --force-overwrite=true `
  -o "$OUT_DIR\graph_decode" `
  $PY $BENCH --stages stage4 --prompt-len 128 --gen-len 64 --warmup 1 --repeat 1
if ($LASTEXITCODE -ne 0) { Write-Error "CUDA Graph 抓取失败 (exit=$LASTEXITCODE)"; exit $LASTEXITCODE }

Write-Host "`n完成! 已生成以下报告："
Get-ChildItem "$OUT_DIR\*.nsys-rep" | Select-Object Name, @{N='MB';E={[math]::Round($_.Length/1MB,2)}}, LastWriteTime
