You can learn about the case 1 workflow through the examples of gelu, mean, and mul ops.

**Note that** currently gelu, mean, and mul are already supported in torch-spyre. If you want to follow the procedures in the below links as your practice, you should remove them from torch-spyre by applying patch:
[remove gelu, mean, and mul](https://github.com/torch-spyre/torch-spyre/wiki/diff/remove_gelu_mean_mul.diff)
```
patch -p1 < remove.diff
```


* [Gelu](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-gelu)
* [Mean](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-mean)
* [Mul](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-mul)

