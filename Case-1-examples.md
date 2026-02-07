You can learn about the case 1 workflow through the examples of gelu, mean, and mul ops.

1. Find target op in existing DDLs
    * For example, you can find DeepTools supports [gelu](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/unary_parallel.ddl#L17) in unary_parallel.ddl. 
    * Also, [mean](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/summeanmaxexx2.ddl#L44) is in summeanmaxexx2.ddl.
    * [Mul](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/broadcast_ops.ddl#L19) is in broadcast_ops.ddl.
2. Check if target op is decomposed into sub ops. 
    * For example, gelu is decomposed and this is not what we want because we want to associate gelu op with gelu in DDL.
    * In contrast, mean is not decomposed. We can skip step 4.
    * Mul is not decomposed anymore. In such a case, we can just go step 3 and done! You don't need any other steps.

**Note that** currently gelu, mean, and mul are already supported in torch-spyre, so if you want to reproduce the procedures in the below links as your practice, you need to disable them in torch-spyre

To remove gelu, mean, and mul, apply patch in the below link:
[Patch to remove gelu, mean, and mul](https://github.com/torch-spyre/torch-spyre/wiki/diff/remove_gelu_mean_mul.diff)
```
patch -p1 < remove.diff
```

* [Gelu](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-gelu)
* [Mean](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-mean)
* [Mul](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-mul)

