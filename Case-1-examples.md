You can learn about the Case 1 workflow through the examples of the gelu, mean, and mul ops. 

Overall compilation flow is as follows:
<p align="center">
  <img
    width="200"
    alt="Overall Flow of SDSC Generation"
    src="https://github.com/user-attachments/assets/ec8658b2-236b-49b0-b770-e3633380e6b5"
  />
</p>


Note that gelu, mean, and mul are already supported in torch-spyre. If you want to go beyond just reading the procedures and actually follow them step by step as hands-on practice, you should remove these ops from torch-spyre by applying a patch.:
[remove gelu, mean, and mul](https://github.com/torch-spyre/torch-spyre/wiki/diff/remove_gelu_mean_mul.diff)
```
patch -p1 < remove.diff
```


* [Gelu](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-gelu)
* [Mean](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-mean)
* [Mul](https://github.com/torch-spyre/torch-spyre/wiki/Case-1-examples-%E2%80%90-mul)

