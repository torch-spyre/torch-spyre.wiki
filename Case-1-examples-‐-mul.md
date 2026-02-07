1. Find target op in existing DDLs

    * [Mul](https://github.ibm.com/ai-chip-toolchain/deeptools/blob/master/ddc/ddl_templates/broadcast_ops.ddl#L19) is in broadcast_ops.ddl.

2. Check if target op is decomposed into sub ops. 

    * Mul is not decomposed. In such a case, we can just go step 3 and done! You don't need any other steps.


