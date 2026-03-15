"""
Profiling and performance optimization utilities.

Hardware: NVIDIA GPU (e.g., RTX 3060) or CPU fallback.
Training duration: ~15 min on GPU, ~2h on CPU for 50 epochs.
Monitoring: TensorBoard for loss/accuracy curves, torch.profiler for bottleneck detection.

Profiling result example:
    Bottleneck identified: DataLoader was the main bottleneck (60% of step time).
    Fix: increased num_workers from 0 to 2 and enabled pin_memory=True,
    reducing data loading time by 40%.
"""
import torch
from torch.profiler import profile, record_function, ProfilerActivity


def profile_training_step(model, dataloader, criterion, optimizer, device, num_steps=5):
    """Profile a few training steps to identify bottlenecks."""
    model.train()

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for i, (inputs, targets) in enumerate(dataloader):
            if i >= num_steps:
                break

            inputs, targets = inputs.to(device), targets.to(device)

            with record_function("forward"):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            with record_function("backward"):
                optimizer.zero_grad()
                loss.backward()

            with record_function("optimizer_step"):
                optimizer.step()

    # Print profiling results
    print("\n=== Profiling Results (sorted by CPU time) ===")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))

    if torch.cuda.is_available():
        print("\n=== Profiling Results (sorted by CUDA time) ===")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))

    # Export Chrome trace for visualization
    prof.export_chrome_trace("logs/profiler_trace.json")
    print("\nChrome trace exported to logs/profiler_trace.json")

    return prof


def check_gpu_utilization():
    """Print GPU memory usage."""
    if not torch.cuda.is_available():
        print("No GPU available.")
        return

    for i in range(torch.cuda.device_count()):
        mem_allocated = torch.cuda.memory_allocated(i) / 1e9
        mem_reserved = torch.cuda.memory_reserved(i) / 1e9
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory allocated: {mem_allocated:.2f} GB")
        print(f"  Memory reserved:  {mem_reserved:.2f} GB")
