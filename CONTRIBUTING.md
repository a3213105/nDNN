# Contributing to nDNN

Thank you for your interest in contributing to nDNN!

## Build Requirements

- GCC 11+ with AMX support
- CMake 3.20+
- Intel CPU with AMX support (Sapphire Rapids or later)
- TBB (Threading Building Blocks) for parallel execution

## Building

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Testing

Run the test suite:

```bash
cd build
./test_ndnn
```

## Code Style

- Follow existing code style
- Use C++17 features
- Add tests for new features
- Update documentation

## Submitting Changes

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Issues

Please report bugs and feature requests via GitHub issues.