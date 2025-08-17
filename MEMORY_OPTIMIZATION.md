# Memory Optimization Guide for WaveJEPA Training

This guide explains the memory optimization features implemented to prevent hanging during VizDoom training.

## Problem Description

During training, the system may hang due to:
1. **High GPU memory usage** from large batch sizes and model parameters
2. **RAM exhaustion** from replay buffer and tensor operations
3. **Memory leaks** from accumulated gradients and intermediate tensors
4. **Inefficient tensor operations** that create unnecessary copies

## Memory Optimization Features

### 1. Automatic Memory Monitoring

The training script now includes real-time memory monitoring:

```python
# Memory usage tracking
memory_usage = get_memory_usage()
# Returns: {'ram_used_gb': 4.2, 'ram_percent': 65.3, 'gpu_allocated_gb': 3.1, 'gpu_reserved_gb': 4.5}
```

**Usage:**
```bash
python -m wavejepa.cli.train_vizdoom --enable-memory-optimization --memory-monitor-interval 1000
```

### 2. Dynamic Batch Size Optimization

Automatically adjusts batch size based on available GPU memory:

```python
# Estimates optimal batch size based on GPU memory and image dimensions
optimal_batch_size = optimize_batch_size(base_batch_size, device, img_size, stack)
```

**Usage:**
```bash
python -m wavejepa.cli.train_vizdoom --enable-memory-optimization --batch-size 64
# Will automatically reduce to optimal size if needed
```

### 3. Gradient Accumulation

Processes smaller batches and accumulates gradients to simulate larger batch sizes:

```bash
python -m wavejepa.cli.train_vizdoom --gradient-accumulation-steps 4 --batch-size 16
# Effectively trains with batch size 64 using only 16 samples at a time
```

### 4. Chunked Processing

Processes training data in smaller chunks to reduce peak memory usage:

```python
# In agent training methods
chunk_size = min(batch_size, 16)  # Process 16 samples at a time
for i in range(0, batch_size, chunk_size):
    # Process chunk
    # Clear intermediate tensors
    del chunk_tensors
```

### 5. Automatic Memory Clearing

Automatically clears memory when usage is high:

```python
# Clear memory if usage exceeds thresholds
if memory_usage['ram_percent'] > 80 or memory_usage['gpu_allocated_gb'] > 8:
    clear_memory()  # Runs gc.collect() and torch.cuda.empty_cache()
```

### 6. PyTorch Memory Optimizations

Enables PyTorch memory optimization features:

```python
# Enable memory-efficient operations
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
```

## Configuration Options

### Command Line Flags

```bash
# Enable memory optimization
--enable-memory-optimization

# Memory monitoring interval (steps)
--memory-monitor-interval 1000

# Gradient accumulation steps
--gradient-accumulation-steps 2

# Batch size (will be optimized if memory optimization is enabled)
--batch-size 32

# Image size (smaller = less memory)
--img-size 64

# Frame stack (smaller = less memory)
--stack 4
```

### Memory-Optimized Configuration File

Use the provided memory-optimized configuration:

```bash
python -m wavejepa.cli.train_vizdoom --config examples/config_vizdoom_memory_optimized.yaml
```

This configuration includes:
- Reduced image size (64x64 instead of 96x96)
- Smaller batch size (16 instead of 64)
- Disabled memory-intensive features (monitors, skills, LLM)
- Reduced model dimensions
- Shorter episodes and planning horizons

## Memory Usage Guidelines

### For Different Hardware Configurations

#### Low Memory (8GB RAM, 4GB GPU)
```bash
python -m wavejepa.cli.train_vizdoom \
    --enable-memory-optimization \
    --batch-size 8 \
    --img-size 48 \
    --stack 3 \
    --gradient-accumulation-steps 4 \
    --memory-monitor-interval 500
```

#### Medium Memory (16GB RAM, 8GB GPU)
```bash
python -m wavejepa.cli.train_vizdoom \
    --enable-memory-optimization \
    --batch-size 16 \
    --img-size 64 \
    --stack 4 \
    --gradient-accumulation-steps 2 \
    --memory-monitor-interval 1000
```

#### High Memory (32GB+ RAM, 12GB+ GPU)
```bash
python -m wavejepa.cli.train_vizdoom \
    --enable-memory-optimization \
    --batch-size 32 \
    --img-size 96 \
    --stack 4 \
    --memory-monitor-interval 2000
```

## Troubleshooting Memory Issues

### 1. Out of Memory (OOM) Errors

**Symptoms:** Training crashes with CUDA out of memory error

**Solutions:**
```bash
# Reduce batch size
--batch-size 8

# Use gradient accumulation
--gradient-accumulation-steps 4

# Reduce image size
--img-size 48

# Use memory-optimized config
--config examples/config_vizdoom_memory_optimized.yaml
```

### 2. System Hanging

**Symptoms:** Training appears to freeze, no progress updates

**Solutions:**
```bash
# Enable memory monitoring
--enable-memory-optimization --memory-monitor-interval 500

# Reduce replay buffer size
--buffer-size 25000

# Use CPU if GPU memory is insufficient
--device cpu
```

### 3. Slow Training

**Symptoms:** Training is very slow, high memory usage

**Solutions:**
```bash
# Increase gradient accumulation
--gradient-accumulation-steps 8

# Reduce training frequency
--train-interval 20

# Use smaller models
--encoder conv  # Instead of vit
```

## Memory Monitoring and Debugging

### Real-time Monitoring

The training script provides real-time memory usage information:

```
[blue]Memory usage at step 1000: {'ram_used_gb': 4.2, 'ram_percent': 65.3, 'gpu_allocated_gb': 3.1, 'gpu_reserved_gb': 4.5}
[blue]Memory: RAM 4.2GB, GPU 3.1GB
```

### Memory Thresholds

The system automatically clears memory when:
- RAM usage > 80%
- GPU allocated memory > 8GB
- Every 1000 steps (configurable)

### Manual Memory Clearing

You can manually trigger memory clearing by interrupting training (Ctrl+C) and restarting with memory optimization enabled.

## Best Practices

1. **Start Small:** Begin with the memory-optimized configuration and gradually increase parameters
2. **Monitor Memory:** Always enable memory monitoring during development
3. **Use Gradient Accumulation:** For large effective batch sizes with small memory footprint
4. **Clear Memory Regularly:** Let the automatic clearing handle memory management
5. **Profile Memory:** Use the memory monitoring to identify bottlenecks

## Advanced Memory Optimization

### Custom Memory Management

For advanced users, you can modify the memory optimization functions:

```python
# In train_vizdoom.py
def custom_memory_clear():
    """Custom memory clearing strategy"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    # Add custom cleanup here
```

### Memory Profiling

Use PyTorch's memory profiler for detailed analysis:

```python
import torch.profiler

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    profile_memory=True
) as prof:
    # Training code here
    pass

print(prof.key_averages().table(sort_by="cuda_memory_usage", row_limit=10))
```

## Conclusion

The memory optimization features should prevent hanging during training by:
- Monitoring memory usage in real-time
- Automatically adjusting parameters based on available memory
- Processing data in smaller chunks
- Clearing memory when usage is high
- Using memory-efficient PyTorch operations

If you still experience memory issues, try the memory-optimized configuration file and gradually increase parameters as your hardware allows.
