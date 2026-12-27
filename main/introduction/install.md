# Install

To install MO-Gymnasium, use:

```bash
pip install mo-gymnasium
```

This does not include dependencies for all families of environments (some can be problematic to install on certain systems). You can install these dependencies for one family like `pip install "mo-gymnasium[mujoco]"` or use `pip install "mo-gymnasium[all]"` to install all dependencies.

The `mario` extra requires Python 3.13 or newer for NumPy 2 support. On Python 3.11 and 3.12, `all` omits this extra.
