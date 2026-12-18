# Changelog

## [0.2.0](https://github.com/jackbmontgomery/diffsol-jax/compare/v0.1.0...v0.2.0) (2026-12-18)


### Features

* fall back to per-lane solves for vmap with events ([382bda2](https://github.com/jackbmontgomery/diffsol-jax/commit/382bda2608f6c9efa6dbada7fcfd1413d9bb4740))
* gradients through events via forward sensitivities ([1aeb7e7](https://github.com/jackbmontgomery/diffsol-jax/commit/1aeb7e7c6bad2bb6db7e7d37efb2d9e888389a3d))
* support discrete events with root and reset functions ([d12608c](https://github.com/jackbmontgomery/diffsol-jax/commit/d12608c5d4a4baf875a18fdb05387a9a6577a281))


### Bug Fixes

* accept the padded column strides of the faer matrix types ([0243c78](https://github.com/jackbmontgomery/diffsol-jax/commit/0243c78455a2d97d6a5edba7bb2861d3f207c775))
* precompile the variants the faer_sparse sparsity probe calls ([7e8683e](https://github.com/jackbmontgomery/diffsol-jax/commit/7e8683ed5c05527d1aa3a8492f5dd1d9a16e5aff))
* reject linear_solver='klu' when the problem is built ([246f190](https://github.com/jackbmontgomery/diffsol-jax/commit/246f19070054c57e1f8106b0d4fc4ac352d24288))
* report a freed model instead of a params shape mismatch ([91e4732](https://github.com/jackbmontgomery/diffsol-jax/commit/91e4732b0aeb9bfddf13330ccf4088fa252b8081))


### Documentation

* add a discrete events page ([a88fea1](https://github.com/jackbmontgomery/diffsol-jax/commit/a88fea1104a8a3e75ab6f26bab019bdd14a1e255))
* add a reaction-diffusion PDE example ([59de6c0](https://github.com/jackbmontgomery/diffsol-jax/commit/59de6c07f207d5c9fc818e23cb61ad506bcc452b))
* add sparse jacobians to list of features ([ffd3d2d](https://github.com/jackbmontgomery/diffsol-jax/commit/ffd3d2de991943b95d34b9ed82e84e0f3bc80933))

## 0.1.0 (2026-12-03)


### ⚠ BREAKING CHANGES

* solve(problem, y0, params, t_eval)
* the state and the parameters are both pytrees
* the problem owns its solver, and the cache is gone
* ODEProblem holds the equations, solve() takes everything else
* vendor PJRT-based architecture from diffsol diffsol-jax2 example

### Features

* added extra cpu flag for pjrt plugin ([8874fcd](https://github.com/jackbmontgomery/diffsol-jax/commit/8874fcdc51a549a4b9068954d152005d1f7c0117))
* added extra cpu flag for pjrt plugin ([8625005](https://github.com/jackbmontgomery/diffsol-jax/commit/862500541e9fb3a931a94d17cdded233b01b59ed))
* added jax primitive ([9903ded](https://github.com/jackbmontgomery/diffsol-jax/commit/9903dedea84d19be7efced959095e2d827c27918))
* adding f32 ([2185d3d](https://github.com/jackbmontgomery/diffsol-jax/commit/2185d3dd9f7ed2a267b9b289600c099917be7a28))
* adding f32 ([aa87ec4](https://github.com/jackbmontgomery/diffsol-jax/commit/aa87ec44c4670de8c1d48e7f047e9cde6fe831cc))
* DAE support (singular mass matrices) ([ec29a29](https://github.com/jackbmontgomery/diffsol-jax/commit/ec29a299f66d94d47164d31e570fb336a536ae3b))
* f32 solves ([3dc019a](https://github.com/jackbmontgomery/diffsol-jax/commit/3dc019a4f28ac698e383434cc456163413514289))
* find the CPU PJRT plugin without an environment variable ([8ae917c](https://github.com/jackbmontgomery/diffsol-jax/commit/8ae917c842d76c4f1962eb729ebdfc6fe88f9439))
* h0 as solve field ([550900c](https://github.com/jackbmontgomery/diffsol-jax/commit/550900ced55c23b8c87a83440a76642bbe99633c))
* h0 as solve field ([7cd9c41](https://github.com/jackbmontgomery/diffsol-jax/commit/7cd9c41a01cd347987c1eb9df23fba34e96494c4))
* ODEProblem holds the equations, solve() takes everything else ([236e823](https://github.com/jackbmontgomery/diffsol-jax/commit/236e82397565deb55b241757991e075c24b5be5a))
* pytree variables ([90f3baf](https://github.com/jackbmontgomery/diffsol-jax/commit/90f3baf3badf7ef2ac0c16cd129de9d59bff1cba))
* register the solves as hijax primitives ([fce1983](https://github.com/jackbmontgomery/diffsol-jax/commit/fce19839a0b1d0339095e6a4609e26e3ca50cd4a))
* registry for the ode problem ([0c9aa1e](https://github.com/jackbmontgomery/diffsol-jax/commit/0c9aa1e3e57c37a60ea2ee81f3199de18a9d4673))
* simplify to custom vjp and remove llvm ([8ce9a19](https://github.com/jackbmontgomery/diffsol-jax/commit/8ce9a196a287769552ef561ba74a3c39bdbbe3a2))
* t_span -&gt; t_eval ([55da4df](https://github.com/jackbmontgomery/diffsol-jax/commit/55da4dfcb9eb8041a1c37c27b50dc00498fc10b3))
* t_span -&gt; t_eval ([8380ee8](https://github.com/jackbmontgomery/diffsol-jax/commit/8380ee8a63f00b30f60611f84f33f973e770cb16))
* the state and the parameters are both pytrees ([e0d214a](https://github.com/jackbmontgomery/diffsol-jax/commit/e0d214a3fd0bb5474cb5d9efea709e9bbd9c47bd))
* the System class ([09cc1a4](https://github.com/jackbmontgomery/diffsol-jax/commit/09cc1a4180ba06876126d52816afc348045e1a9b))
* update dtype to align the x64 config ([8540f2d](https://github.com/jackbmontgomery/diffsol-jax/commit/8540f2dff8c23f07b77fcb7ddfb586733ad90201))
* update test and docs with f32 ([ddb1a63](https://github.com/jackbmontgomery/diffsol-jax/commit/ddb1a63d42603df456e53a191326253106811f43))
* vendor PJRT-based architecture from diffsol diffsol-jax2 example ([9d51965](https://github.com/jackbmontgomery/diffsol-jax/commit/9d51965d231ecd64385e7a0cfa22ba47bfd4f2df))


### Bug Fixes

* bump pinned diffsol-c ref and fix ruff import-sort lint errors ([d1c005a](https://github.com/jackbmontgomery/diffsol-jax/commit/d1c005a0624a95a2a8170730ab1ea16c7f3e461a))
* expand GITHUB_WORKSPACE in shell, not github.workspace, for the containerized build ([8aabaf1](https://github.com/jackbmontgomery/diffsol-jax/commit/8aabaf1f64730e1a4639412901c99ed9bd2ae8c0))
* ffi order call ([faea7a1](https://github.com/jackbmontgomery/diffsol-jax/commit/faea7a1c08dc620defb894b13184ee85c17a48ae))
* issue with default solver ([f2ebc01](https://github.com/jackbmontgomery/diffsol-jax/commit/f2ebc01b1d0ecca88a93b630c60a9f746846a570))
* make System visible to static type checkers ([f0a3da3](https://github.com/jackbmontgomery/diffsol-jax/commit/f0a3da3709f8a091404874fd2b6cc2fe30f41b8b))
* pin CI Python, add a lean test dependency group, bump macOS runner ([cdaebf1](https://github.com/jackbmontgomery/diffsol-jax/commit/cdaebf1cfe1153baa484dadd43e768e7ec985157))
* quieten the PJRT plugin's spurious compile-time error logs ([72eb987](https://github.com/jackbmontgomery/diffsol-jax/commit/72eb987ce60fdae34729ecb46a335698604cad8a))
* update stale error message match in test_args.py ([bb7dd25](https://github.com/jackbmontgomery/diffsol-jax/commit/bb7dd25592b72f50760e3653e6c525054c2d9aaa))


### Documentation

* first pass at documentation website ([8ad5a3a](https://github.com/jackbmontgomery/diffsol-jax/commit/8ad5a3a1991e5f6f60a6661f95b71a770d54be1a))
* fix B023 lints in the robertson example ([3921932](https://github.com/jackbmontgomery/diffsol-jax/commit/3921932b8aa730b7fcbe26d5c66a86bf65cd2b00))
* fix B023 lints in the robertson example ([0405912](https://github.com/jackbmontgomery/diffsol-jax/commit/040591229a5f40aa8fe5a03501e5d6f9be4e109a))
* move explanation out of the source and audit the docs ([7d382fa](https://github.com/jackbmontgomery/diffsol-jax/commit/7d382fa16bda7fe3bb708734d4b067ccd1ecf491))
* pytree variables in the guide, API overview and spec ([04c29e2](https://github.com/jackbmontgomery/diffsol-jax/commit/04c29e2c57ca8fa9935b97444854080d8d492852))
* rewrite benchmarks as a comparison against diffrax ([824205c](https://github.com/jackbmontgomery/diffsol-jax/commit/824205ce36f67083df2721f3cbb5fe05234ce63c))
* rewrite for the PJRT architecture and the Model API ([a9dd644](https://github.com/jackbmontgomery/diffsol-jax/commit/a9dd644476a2b2d2498dcdd7b58d2bc7b9255df3))
* rewrite README for the PJRT architecture ([1c46ad6](https://github.com/jackbmontgomery/diffsol-jax/commit/1c46ad67a6efe95bd2a1547ae91ca4e2a5dd20c5))
* udpated dtype copy ([6997e57](https://github.com/jackbmontgomery/diffsol-jax/commit/6997e57bc8542f30b234ae2af4d34102da55cacb))
* update docs and benchmarks ([ceecb1a](https://github.com/jackbmontgomery/diffsol-jax/commit/ceecb1a718d8df9656ab0c87eb4be11ace335231))
* update logo ([efe9ec4](https://github.com/jackbmontgomery/diffsol-jax/commit/efe9ec4c0cea580003492db602c72c0b58fe5ef1))
* update releasing ([3db1b4b](https://github.com/jackbmontgomery/diffsol-jax/commit/3db1b4b39a680dcfb9cb615ed24cda2822c4760f))
* updated docs and format ([53efb3b](https://github.com/jackbmontgomery/diffsol-jax/commit/53efb3bbcc7f37dc733119f080008333bdb588c3))
* updated docs and format and small bug fix for windows wheels ([1a92e5e](https://github.com/jackbmontgomery/diffsol-jax/commit/1a92e5eadbaf8e6a68f5ecc1a026514d9725f66f))
* updated gradient maths error ([dacb39c](https://github.com/jackbmontgomery/diffsol-jax/commit/dacb39cb471135ac8bf5e4c23112abfc214e69bd))
* updated readme ([6a6b2c6](https://github.com/jackbmontgomery/diffsol-jax/commit/6a6b2c6576273c5ef1dd4e37bc02426fe15cae78))
* updated readme ([c4bd030](https://github.com/jackbmontgomery/diffsol-jax/commit/c4bd030f0c68d55202c3a6077bf52096d3ad9600))


### Code Refactoring

* solve(problem, y0, params, t_eval) ([d49670f](https://github.com/jackbmontgomery/diffsol-jax/commit/d49670f4e4fd973c3c54419f5c5f2b553167ec1e))
* the problem owns its solver, and the cache is gone ([fc49f89](https://github.com/jackbmontgomery/diffsol-jax/commit/fc49f89a2e9734aabd9ae48ac9f59e52ec4429f8))
