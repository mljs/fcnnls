# Changelog

## [3.2.0](https://github.com/mljs/fcnnls/compare/v3.1.0...v3.2.0) (2026-12-17)


### Features

* decompose the matrix into blocs when possible before calculating fcnnls ([81de962](https://github.com/mljs/fcnnls/commit/81de96223c6a2f0d22de06192bcab37a8be9488a))


### Performance Improvements

* avoid quadratic work in the optimality check ([e3cc09c](https://github.com/mljs/fcnnls/commit/e3cc09c62aebb6becb6be7a0e24a4a04787a0d83))

## [3.1.0](https://github.com/mljs/fcnnls/compare/v3.0.0...v3.1.0) (2026-06-23)


### Features

* migrate package to ESM and align with current tooling ([4282e28](https://github.com/mljs/fcnnls/commit/4282e28240993e845744e6afa2b3d982a729a25e))


### Performance Improvements

* use Matrix.gram() for XtX ([#28](https://github.com/mljs/fcnnls/issues/28)) ([36f1705](https://github.com/mljs/fcnnls/commit/36f1705912f59c1a7e49b4762b3768e01624d016))

## [3.0.0](https://github.com/mljs/fcnnls/compare/v2.1.0...v3.0.0) (2023-10-09)


### ⚠ BREAKING CHANGES

* main functions return the same type
* use named exports in functions
* new output and a few features ([#21](https://github.com/mljs/fcnnls/issues/21))

### Features

* intercepting at other than zero ([1ec8a91](https://github.com/mljs/fcnnls/commit/1ec8a91d2f56790cef072ade17679573db50788c))
* log some execution information ([1ec8a91](https://github.com/mljs/fcnnls/commit/1ec8a91d2f56790cef072ade17679573db50788c))
* new output and a few features ([#21](https://github.com/mljs/fcnnls/issues/21)) ([1ec8a91](https://github.com/mljs/fcnnls/commit/1ec8a91d2f56790cef072ade17679573db50788c))


### Bug Fixes

* citation links ([66723d9](https://github.com/mljs/fcnnls/commit/66723d967a5a9d1502cea9d69465fdd7f6ab251a))


### Documentation

* add Michael orcid ([16fb211](https://github.com/mljs/fcnnls/commit/16fb211224659051fe7f45d98a5a383d06a8c1a5))
* add orcid ([45f0c57](https://github.com/mljs/fcnnls/commit/45f0c57b24a00dfbeaec752ca9fb62212f7eaba4))


### Code Refactoring

* main functions return the same type ([1ec8a91](https://github.com/mljs/fcnnls/commit/1ec8a91d2f56790cef072ade17679573db50788c))
* use named exports in functions ([1ec8a91](https://github.com/mljs/fcnnls/commit/1ec8a91d2f56790cef072ade17679573db50788c))

## [2.1.0](https://github.com/mljs/fcnnls/compare/v2.0.1...v2.1.0) (2023-08-10)


### Features

* add CITATION.cff ([a75058b](https://github.com/mljs/fcnnls/commit/a75058b1621438ae0208dd23fabf7600b7aae641))

## [2.0.1](https://github.com/mljs/fcnnls/compare/v2.0.0...v2.0.1) (2023-08-07)


### Documentation

* fix docs deployment ([ca6e0dc](https://github.com/mljs/fcnnls/commit/ca6e0dcccbcd0ea58a32d270a82da8b551e0e514))

## [2.0.0](https://github.com/mljs/fcnnls/compare/v1.1.4...v2.0.0) (2023-08-04)


### ⚠ BREAKING CHANGES

* migrate to typescript ([#15](https://github.com/mljs/fcnnls/issues/15))

### Code Refactoring

* migrate to typescript ([#15](https://github.com/mljs/fcnnls/issues/15)) ([f17b1a1](https://github.com/mljs/fcnnls/commit/f17b1a10b8b546a78242d6551c9225e7a2705c3e))

## [1.1.4](https://github.com/mljs/fcnnls/compare/v1.1.3...v1.1.4) (2023-07-27)


### Bug Fixes

* rollup config ([c2ca074](https://github.com/mljs/fcnnls/commit/c2ca074462b1f15d8574a98cce87601a842d665c))

## [1.1.3](https://github.com/mljs/fcnnls/compare/v1.1.2...v1.1.3) (2023-07-27)


### Bug Fixes

* convergence and add gradientTolerance ([#11](https://github.com/mljs/fcnnls/issues/11)) ([d29163c](https://github.com/mljs/fcnnls/commit/d29163c14186fb8b9803d5dfe12e81631a9fd5ed))

## [1.1.2](https://github.com/mljs/fcnnls/compare/v1.1.1...v1.1.2) (2022-10-08)


### Bug Fixes

* fix links and update dependencies ([6f915b7](https://github.com/mljs/fcnnls/commit/6f915b77021fc8ea775b35ef52a6e4fbc63ff4e4))

### [1.1.1](https://github.com/mljs/fcnnls/compare/v1.1.0...v1.1.1) (2021-05-17)

# [1.1.0](https://github.com/mljs/fcnnls/compare/v1.0.0...v1.1.0) (2019-08-20)



# 1.0.0 (2019-08-16)


### Bug Fixes

* fix sort call and tests for node 10 ([1a2ea08](https://github.com/mljs/fcnnls/commit/1a2ea08))
