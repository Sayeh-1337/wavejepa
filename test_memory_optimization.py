#!/usr/bin/env python3
"""Test script for memory optimization features."""

import sys
import os
import gc
import psutil
import torch
import numpy as np
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from wavejepa.cli.train_vizdoom import get_memory_usage, clear_memory, optimize_batch_size


def test_memory_monitoring():
    """Test memory monitoring functionality."""
    print("Testing memory monitoring...")
    
    # Test memory usage function
    memory_usage = get_memory_usage()
    print(f"Current memory usage: {memory_usage}")
    
    # Verify all required keys are present
    required_keys = ['ram_used_gb', 'ram_percent', 'gpu_allocated_gb', 'gpu_reserved_gb']
    for key in required_keys:
        assert key in memory_usage, f"Missing key: {key}"
        assert isinstance(memory_usage[key], (int, float)), f"Invalid type for {key}: {type(memory_usage[key])}"
    
    print("✓ Memory monitoring test passed")


def test_memory_clearing():
    """Test memory clearing functionality."""
    print("Testing memory clearing...")
    
    # Get initial memory usage
    initial_memory = get_memory_usage()
    print(f"Initial memory: {initial_memory}")
    
    # Create some tensors to consume memory
    if torch.cuda.is_available():
        test_tensor = torch.randn(1000, 1000, device='cuda')
        print(f"Created test tensor on GPU: {test_tensor.shape}")
    
    # Create some numpy arrays
    test_array = np.random.randn(1000, 1000)
    print(f"Created test array: {test_array.shape}")
    
    # Clear memory
    clear_memory()
    
    # Get memory after clearing
    final_memory = get_memory_usage()
    print(f"Final memory: {final_memory}")
    
    print("✓ Memory clearing test passed")


def test_batch_size_optimization():
    """Test batch size optimization."""
    print("Testing batch size optimization...")
    
    # Test CPU optimization
    cpu_batch_size = optimize_batch_size(64, "cpu", 96, 4)
    print(f"CPU optimized batch size: {cpu_batch_size}")
    assert cpu_batch_size <= 32, f"CPU batch size too large: {cpu_batch_size}"
    
    # Test GPU optimization (if available)
    if torch.cuda.is_available():
        gpu_batch_size = optimize_batch_size(64, "cuda", 96, 4)
        print(f"GPU optimized batch size: {gpu_batch_size}")
        assert gpu_batch_size <= 64, f"GPU batch size too large: {gpu_batch_size}"
        assert gpu_batch_size >= 8, f"GPU batch size too small: {gpu_batch_size}"
    
    print("✓ Batch size optimization test passed")


def test_memory_efficiency():
    """Test memory efficiency of tensor operations."""
    print("Testing memory efficiency...")
    
    # Test chunked processing simulation
    batch_size = 32
    chunk_size = 8
    
    # Simulate chunked processing
    total_memory_used = 0
    for i in range(0, batch_size, chunk_size):
        end_idx = min(i + chunk_size, batch_size)
        chunk = torch.randn(end_idx - i, 64, 64, 4)  # Simulate image batch
        
        # Simulate processing
        processed = chunk * 2.0
        
        # Track memory usage
        if torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated() / (1024**3)  # GB
            total_memory_used = max(total_memory_used, memory_used)
        
        # Clear chunk to simulate memory management
        del chunk, processed
    
    print(f"Peak memory usage during chunked processing: {total_memory_used:.2f} GB")
    print("✓ Memory efficiency test passed")


def main():
    """Run all memory optimization tests."""
    print("Running memory optimization tests...")
    print("=" * 50)
    
    try:
        test_memory_monitoring()
        test_memory_clearing()
        test_batch_size_optimization()
        test_memory_efficiency()
        
        print("=" * 50)
        print("✓ All memory optimization tests passed!")
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
