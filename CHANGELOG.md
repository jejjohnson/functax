# Changelog

## [0.0.23](https://github.com/jejjohnson/functax/compare/v0.0.22...v0.0.23) (2026-12-25)


### Features

* **interp:** add inverse_distance_direct, IDW on SciPy that runs without JAX ([#253](https://github.com/jejjohnson/functax/issues/253)) ([4a1bec7](https://github.com/jejjohnson/functax/commit/4a1bec740fadd50ff3a32a839310c7ed81445023)), refs [#252](https://github.com/jejjohnson/functax/issues/252)

## [0.0.22](https://github.com/jejjohnson/functax/compare/v0.0.21...v0.0.22) (2026-12-24)


### Bug Fixes

* **geometry:** keep the digits of the area of a small spherical polygon ([#250](https://github.com/jejjohnson/functax/issues/250)) ([6685362](https://github.com/jejjohnson/functax/commit/6685362f96ab7b98f2ed8e4b98d9b6b9d47520b3))

## [0.0.21](https://github.com/jejjohnson/functax/compare/v0.0.20...v0.0.21) (2026-12-24)


### Features

* **basis:** add hat_features, the piecewise-linear windows on knots in time ([#249](https://github.com/jejjohnson/functax/issues/249)) ([10ce218](https://github.com/jejjohnson/functax/commit/10ce218dc83ef2980921e85868336fbb54d4d433)), refs [#179](https://github.com/jejjohnson/functax/issues/179)


### Bug Fixes

* **interp:** build sphere cells in float64 and read affine grids with wide bases ([#243](https://github.com/jejjohnson/functax/issues/243)) ([b5dba18](https://github.com/jejjohnson/functax/commit/b5dba1877944130b211ce9af1727ee1c6daf9921)), refs [#177](https://github.com/jejjohnson/functax/issues/177) [#178](https://github.com/jejjohnson/functax/issues/178)

## [0.0.20](https://github.com/jejjohnson/functax/compare/v0.0.19...v0.0.20) (2026-12-24)


### Features

* **interp:** export a plan's weights as a SciPy sparse matrix ([#246](https://github.com/jejjohnson/functax/issues/246)) ([6ecddf0](https://github.com/jejjohnson/functax/commit/6ecddf0398e406529c35aba9e0ac0bfaee452480)), refs [#242](https://github.com/jejjohnson/functax/issues/242)
* **project:** add fill_gaps_direct, a gap fill on SciPy that runs without JAX ([#244](https://github.com/jejjohnson/functax/issues/244)) ([e100b96](https://github.com/jejjohnson/functax/commit/e100b9685f0822a77122700167e484b7183a9ba5)), refs [#240](https://github.com/jejjohnson/functax/issues/240)


### Performance Improvements

* **interp:** build the local RBF weights in one compiled function ([#245](https://github.com/jejjohnson/functax/issues/245)) ([d1b0016](https://github.com/jejjohnson/functax/commit/d1b00169898a4d2243638b08c46e293ade82afee)), refs [#241](https://github.com/jejjohnson/functax/issues/241)

## [0.0.19](https://github.com/jejjohnson/functax/compare/v0.0.18...v0.0.19) (2026-12-24)


### Features

* **basis:** add wave packets under a compact cosine taper ([#238](https://github.com/jejjohnson/functax/issues/238)) ([8dd5dd2](https://github.com/jejjohnson/functax/commit/8dd5dd2a1393a10f2564f14e68345776ded4c9ec))

## [0.0.18](https://github.com/jejjohnson/functax/compare/v0.0.17...v0.0.18) (2026-12-05)


### Features

* **filter:** add filter plans with hand-written adjoints and a self_adjoint flag ([#217](https://github.com/jejjohnson/functax/issues/217)) ([0ee1937](https://github.com/jejjohnson/functax/commit/0ee19379df1ea249a3a7433bdb719f218e97abb9)), closes [#211](https://github.com/jejjohnson/functax/issues/211)
* **transfer:** add functax.transfer with coarsen_grid, Transfer and Galerkin coarse operators ([#215](https://github.com/jejjohnson/functax/issues/215)) ([ebfa40e](https://github.com/jejjohnson/functax/commit/ebfa40e0760c590512a958d8cc492764880ff766)), closes [#212](https://github.com/jejjohnson/functax/issues/212)
* **transfer:** add trace_plan onto a curve rule, and boundary_curve ([#216](https://github.com/jejjohnson/functax/issues/216)) ([fb2ee1c](https://github.com/jejjohnson/functax/commit/fb2ee1c21115d52512312f6535fe617e12370018)), closes [#213](https://github.com/jejjohnson/functax/issues/213)

## [0.0.17](https://github.com/jejjohnson/functax/compare/v0.0.16...v0.0.17) (2026-12-05)


### Features

* **basis:** let eof_basis take the caller's SVD routine ([#209](https://github.com/jejjohnson/functax/issues/209)) ([551c170](https://github.com/jejjohnson/functax/commit/551c1708ef40ca3fe82bc39a005fc5564a1c7e88))
* **geometry:** add P1 finite-element matrices and interpolation as plain arrays ([#210](https://github.com/jejjohnson/functax/issues/210)) ([c05f097](https://github.com/jejjohnson/functax/commit/c05f09702ebd05c1b1772fbdfd4e6e8bf98d62c7))

## [0.0.16](https://github.com/jejjohnson/functax/compare/v0.0.15...v0.0.16) (2026-12-01)


### Features

* **basis:** weighted EOFs on NumPy and JAX, the one EOF implementation ([#205](https://github.com/jejjohnson/functax/issues/205)) ([f601e54](https://github.com/jejjohnson/functax/commit/f601e54fd866672dc2c60c6742c7937ab187579b))
* **filter:** add fft_filter for wide and non-separable kernels ([#193](https://github.com/jejjohnson/functax/issues/193)) ([2ee5f0a](https://github.com/jejjohnson/functax/commit/2ee5f0a5ba267fb6e0fdc31d4e90e17a77196307)), closes [#187](https://github.com/jejjohnson/functax/issues/187)
* **filter:** add separable filters with SciPy boundary modes and masked gaps ([#192](https://github.com/jejjohnson/functax/issues/192)) ([74f3afd](https://github.com/jejjohnson/functax/commit/74f3afd646cbb926a2b907b27c70c71b0ae9a5d8)), closes [#185](https://github.com/jejjohnson/functax/issues/185) [#186](https://github.com/jejjohnson/functax/issues/186)
* **filter:** add sliding windows, window_map, median and percentile filters ([#194](https://github.com/jejjohnson/functax/issues/194)) ([c5bc762](https://github.com/jejjohnson/functax/commit/c5bc762320e9926c72476b0d974c144160e295c6)), closes [#188](https://github.com/jejjohnson/functax/issues/188)
* **filter:** add the bilateral and joint bilateral filters ([#195](https://github.com/jejjohnson/functax/issues/195)) ([93d02bb](https://github.com/jejjohnson/functax/commit/93d02bba61dbe2c8365c10ee2e99b134f7a8bc4b)), closes [#189](https://github.com/jejjohnson/functax/issues/189)
* **filter:** band-pass in Fourier space, and FIR and Butterworth design ([#201](https://github.com/jejjohnson/functax/issues/201)) ([53de016](https://github.com/jejjohnson/functax/commit/53de01652cbee9935648f7dd5914a88fed7d0018))
* **transform:** the 1-D continuous wavelet transform and its mothers, on NumPy and JAX ([#203](https://github.com/jejjohnson/functax/issues/203)) ([d5bed21](https://github.com/jejjohnson/functax/commit/d5bed21c06f698cab759fbd5b7a7faa3d15535d6))
* **transform:** the directional 2-D Morlet wavelet transform, with its cone of influence ([#204](https://github.com/jejjohnson/functax/issues/204)) ([e0fd323](https://github.com/jejjohnson/functax/commit/e0fd323a1a6b06a84357ed1d50423eb629302c08))

## [0.0.15](https://github.com/jejjohnson/functax/compare/v0.0.14...v0.0.15) (2026-11-27)


### Bug Fixes

* **interp:** nearest Binning between explicit edges works when the edges are traced ([#182](https://github.com/jejjohnson/functax/issues/182)) ([f92ac08](https://github.com/jejjohnson/functax/commit/f92ac08b3509692199f3098f133a93db9537c3d4))

## [0.0.14](https://github.com/jejjohnson/functax/compare/v0.0.13...v0.0.14) (2026-11-27)


### Features

* **interp:** linear Binning keeps the mass of samples in the outer half cells, under extent="cells" ([#181](https://github.com/jejjohnson/functax/issues/181)) ([829f9d0](https://github.com/jejjohnson/functax/commit/829f9d0641147d66bd409f368446b810f4808467))


### Bug Fixes

* **interp:** a regional axis with a period is read only where its data reach ([#173](https://github.com/jejjohnson/functax/issues/173)) ([4d4c9f0](https://github.com/jejjohnson/functax/commit/4d4c9f0993b2eef2b38a52d0add0cc8cdcc8a509)), closes [#170](https://github.com/jejjohnson/functax/issues/170)
* **interp:** nearest Binning bins between an axis's explicit edges, so stretched cells get their own samples ([#180](https://github.com/jejjohnson/functax/issues/180)) ([9996ac5](https://github.com/jejjohnson/functax/commit/9996ac571089022a1defa05800f1a95a64eebe84))

## [0.0.13](https://github.com/jejjohnson/functax/compare/v0.0.12...v0.0.13) (2026-11-23)


### Features

* **interp:** a series field computes its slopes once, at the fit ([#165](https://github.com/jejjohnson/functax/issues/165)) ([1465455](https://github.com/jejjohnson/functax/commit/14654559df65e4a30b0c82024121b94736806637)), closes [#162](https://github.com/jejjohnson/functax/issues/162)
* **interp:** unevenly spaced axes are refused by Cubic and BSpline unless index space is asked for ([#166](https://github.com/jejjohnson/functax/issues/166)) ([5812790](https://github.com/jejjohnson/functax/commit/58127906804b3efd1a37b5d5e1a6a46c535fdc07)), closes [#163](https://github.com/jejjohnson/functax/issues/163)

## [0.0.12](https://github.com/jejjohnson/functax/compare/v0.0.11...v0.0.12) (2026-11-19)


### Features

* **plugins:** a Claude Code plugin with a skill shelf and contract cards for functax ([#154](https://github.com/jejjohnson/functax/issues/154)) ([4eed3e2](https://github.com/jejjohnson/functax/commit/4eed3e2f7941026efe78a9719ee541c3efd41071))


### Bug Fixes

* traced Wendland support and sphere radius pass the type check, bspline is zero right of its support ([#161](https://github.com/jejjohnson/functax/issues/161)) ([d540722](https://github.com/jejjohnson/functax/commit/d540722883a764e5515f7b968dc5203a34a3fc83))

## [0.0.11](https://github.com/jejjohnson/functax/compare/v0.0.10...v0.0.11) (2026-11-19)


### Features

* **quad:** grid-shaped weights from cell_area ([#148](https://github.com/jejjohnson/functax/issues/148)) ([b513671](https://github.com/jejjohnson/functax/commit/b513671964e36212f396f6aa62d410192da37ff6)), closes [#147](https://github.com/jejjohnson/functax/issues/147)

## [0.0.10](https://github.com/jejjohnson/functax/compare/v0.0.9...v0.0.10) (2026-11-12)


### Features

* **transform:** move SphericalWaveletTransform in from geonnax ([#139](https://github.com/jejjohnson/functax/issues/139)) ([f44bb64](https://github.com/jejjohnson/functax/commit/f44bb644969b999fa3a1572b998024cd42f79479)), closes [#111](https://github.com/jejjohnson/functax/issues/111)

## [0.0.9](https://github.com/jejjohnson/functax/compare/v0.0.8...v0.0.9) (2026-11-11)


### Bug Fixes

* **interp:** read a derivative at an end node from inside the axis ([#135](https://github.com/jejjohnson/functax/issues/135)) ([9dffc97](https://github.com/jejjohnson/functax/commit/9dffc97c5ca45ccc0dda6c34bc68b7cb67184f60)), closes [#128](https://github.com/jejjohnson/functax/issues/128)
* **interp:** send a nearest tie to the lower coordinate on a decreasing axis ([#136](https://github.com/jejjohnson/functax/issues/136)) ([131bc60](https://github.com/jejjohnson/functax/commit/131bc603cab7d27de770c10d6cea3016abbc5fc5)), closes [#129](https://github.com/jejjohnson/functax/issues/129)

## [0.0.8](https://github.com/jejjohnson/functax/compare/v0.0.7...v0.0.8) (2026-11-11)


### Features

* **interp:** a local RBF over each target's neighbours ([#132](https://github.com/jejjohnson/functax/issues/132)) ([77f4725](https://github.com/jejjohnson/functax/commit/77f4725b0d80c059ee3e0afe9f6a804366322322)), closes [#121](https://github.com/jejjohnson/functax/issues/121)
* **interp:** great-circle weights in InverseDistance ([#131](https://github.com/jejjohnson/functax/issues/131)) ([7dcafe1](https://github.com/jejjohnson/functax/commit/7dcafe1bcd97239510a15431a8372182affa63ec)), closes [#120](https://github.com/jejjohnson/functax/issues/120)

## [0.0.7](https://github.com/jejjohnson/functax/compare/v0.0.6...v0.0.7) (2026-11-11)


### Features

* **geometry:** a one-node Axis ([#124](https://github.com/jejjohnson/functax/issues/124)) ([c380be2](https://github.com/jejjohnson/functax/commit/c380be21cdbafe9fccb6143c6715d4117cfd43ba))
* **geometry:** batched affine transforms and the transform of a slice ([#123](https://github.com/jejjohnson/functax/issues/123)) ([eb6e404](https://github.com/jejjohnson/functax/commit/eb6e404423823cbc16cedd2914e8a60a568cd2fd))
* **geometry:** repeated knots on an Axis ([#125](https://github.com/jejjohnson/functax/issues/125)) ([7bf348a](https://github.com/jejjohnson/functax/commit/7bf348a1029bc07b95999ae128e687f7b6c6e4dc)), closes [#117](https://github.com/jejjohnson/functax/issues/117)
* **interp:** derivatives of the series interpolants ([#126](https://github.com/jejjohnson/functax/issues/126)) ([7675be8](https://github.com/jejjohnson/functax/commit/7675be808cd7ce8d52d0788422eb2806f59aeb65)), closes [#116](https://github.com/jejjohnson/functax/issues/116)


### Bug Fixes

* **interp:** keep a kriging kernel's arrays traceable in its posterior ([#107](https://github.com/jejjohnson/functax/issues/107)) ([9e733b4](https://github.com/jejjohnson/functax/commit/9e733b4a68a95a276814302bc8b770c89140072e))
* **interp:** plan and apply local schemes on zero targets ([#106](https://github.com/jejjohnson/functax/issues/106)) ([2ff069b](https://github.com/jejjohnson/functax/commit/2ff069b83a7f0cc9bcad20c981c4b58864c3d2d7))

## [0.0.6](https://github.com/jejjohnson/functax/compare/v0.0.5...v0.0.6) (2026-11-10)


### Features

* **basis:** add legendre_series from kernellib ([#100](https://github.com/jejjohnson/functax/issues/100)) ([14aa90c](https://github.com/jejjohnson/functax/commit/14aa90cc11c5c96bf362fa4598ccfd76b96ed268)), closes [#47](https://github.com/jejjohnson/functax/issues/47)
* **interp:** add the Chebyshev read-out and clenshaw ([#102](https://github.com/jejjohnson/functax/issues/102)) ([a8936ce](https://github.com/jejjohnson/functax/commit/a8936ce8301bea154059bc240ce277706dc8a3ee)), closes [#43](https://github.com/jejjohnson/functax/issues/43)
* **quad:** add cell_area, the cell-area rule of a grid ([#98](https://github.com/jejjohnson/functax/issues/98)) ([09ea2ff](https://github.com/jejjohnson/functax/commit/09ea2ffcc4080f26897d69529d474a14e148273f)), closes [#59](https://github.com/jejjohnson/functax/issues/59)
* **quad:** add Gauss–Legendre, Clenshaw–Curtis, trapezoid and Simpson rules as data ([#96](https://github.com/jejjohnson/functax/issues/96)) ([e47353c](https://github.com/jejjohnson/functax/commit/e47353c82e5af961fcbaa366f8717bb9828f11f3))
* **quad:** add polyline, a curve rule with arc-length weights and normals ([#99](https://github.com/jejjohnson/functax/issues/99)) ([08450fa](https://github.com/jejjohnson/functax/commit/08450fae8fcafb57aef9f142a253bb89b5c8c94b))
* **quad:** add sphere rules wrapping the geometry grids ([#97](https://github.com/jejjohnson/functax/issues/97)) ([7616ead](https://github.com/jejjohnson/functax/commit/7616ead56e2683d4f9c06ab57980c2f1c8c92d4d)), closes [#45](https://github.com/jejjohnson/functax/issues/45)
* **transform:** add Chebyshev nodes and transforms from spectraldiffx ([#101](https://github.com/jejjohnson/functax/issues/101)) ([1196ec0](https://github.com/jejjohnson/functax/commit/1196ec000897c4437d9b6d554046ced41594b81c)), closes [#46](https://github.com/jejjohnson/functax/issues/46)

## [0.0.5](https://github.com/jejjohnson/functax/compare/v0.0.4...v0.0.5) (2026-11-10)


### Features

* **interp:** add a kernel protocol and RBF interpolation with polyharmonic and Wendland kernels ([#87](https://github.com/jejjohnson/functax/issues/87)) ([93e7f33](https://github.com/jejjohnson/functax/commit/93e7f33b39429449b321bc74352cb268a5017db8)), closes [#36](https://github.com/jejjohnson/functax/issues/36)
* **interp:** add binning and cloud-in-cell as adjoints of a sampling stencil ([#86](https://github.com/jejjohnson/functax/issues/86)) ([06a1ee5](https://github.com/jejjohnson/functax/commit/06a1ee5940e44e6a29d52dfe58c3ec0a8cf4ec10))
* **interp:** add first-order conservative remapping on tensor grids ([#89](https://github.com/jejjohnson/functax/issues/89)) ([2391d7a](https://github.com/jejjohnson/functax/commit/2391d7a006bfc4cb43cfd21ec61b3a56fad9c95c)), closes [#40](https://github.com/jejjohnson/functax/issues/40)
* **interp:** add Fourier resampling of periodic axes as a plan with an adjoint ([#92](https://github.com/jejjohnson/functax/issues/92)) ([78a9c37](https://github.com/jejjohnson/functax/commit/78a9c37c2b93174e7feba52c5c80d5d33b6428b9))
* **interp:** add inverse-distance weighting as a neighbourhood plan ([#84](https://github.com/jejjohnson/functax/issues/84)) ([63f4f1a](https://github.com/jejjohnson/functax/commit/63f4f1adba9f234f394d927ed67104048a736682))
* **interp:** add linear interpolation on a Delaunay triangulation ([#85](https://github.com/jejjohnson/functax/issues/85)) ([3c4cc45](https://github.com/jejjohnson/functax/commit/3c4cc4571d17229aed30c44b7b8fc93e79dbedf4))
* **interp:** add simple, ordinary and universal kriging as a GaussianPlan ([#88](https://github.com/jejjohnson/functax/issues/88)) ([7186fd7](https://github.com/jejjohnson/functax/commit/7186fd7a75e6bed60418157a61c51c3a9d2ab0d0)), closes [#37](https://github.com/jejjohnson/functax/issues/37)
* **interp:** remap conservatively between curvilinear and spherical cells ([#90](https://github.com/jejjohnson/functax/issues/90)) ([c2d7c61](https://github.com/jejjohnson/functax/commit/c2d7c61a551042332a6d72d326480cc02ca84787)), closes [#41](https://github.com/jejjohnson/functax/issues/41)
* **project:** add least-squares, Galerkin and variational fits, with Laplace and biharmonic gap fill ([#91](https://github.com/jejjohnson/functax/issues/91)) ([6457e26](https://github.com/jejjohnson/functax/commit/6457e267a6ceeb51cf9db03016380b2af291f93c))


### Bug Fixes

* **diffops:** annotate the derivative callables so the type hook checks them ([#93](https://github.com/jejjohnson/functax/issues/93)) ([678aad2](https://github.com/jejjohnson/functax/commit/678aad2c5e4f4656e3df2a42d2e8e26360ae8d20))

## [0.0.4](https://github.com/jejjohnson/functax/compare/v0.0.3...v0.0.4) (2026-11-10)


### Features

* **basis:** move geonnax's EOF and graph-Laplacian bases into functax.basis.eigen ([#78](https://github.com/jejjohnson/functax/issues/78)) ([8d42db4](https://github.com/jejjohnson/functax/commit/8d42db4e1b00d1784cc5ceca9acb22a329a305f3)), closes [#19](https://github.com/jejjohnson/functax/issues/19)
* **basis:** move geonnax's radial, Gabor and wavelet bases into functax.basis.local ([#77](https://github.com/jejjohnson/functax/issues/77)) ([f6c05aa](https://github.com/jejjohnson/functax/commit/f6c05aabf63659f312050020c89943c61972b577))
* **diffops:** move geonnax's field derivatives into functax.diffops ([#80](https://github.com/jejjohnson/functax/issues/80)) ([24a8248](https://github.com/jejjohnson/functax/commit/24a82484ae8c14f481c2c44e899f0d794284943d)), closes [#22](https://github.com/jejjohnson/functax/issues/22)
* **transform:** move geonnax's spherical-harmonic transform and NUFFT into functax.transform ([#82](https://github.com/jejjohnson/functax/issues/82)) ([a83b571](https://github.com/jejjohnson/functax/commit/a83b5711406a5a809ead6a5cbf53880266c07d31)), closes [#23](https://github.com/jejjohnson/functax/issues/23)

## [0.0.3](https://github.com/jejjohnson/functax/compare/v0.0.2...v0.0.3) (2026-11-10)


### Features

* **basis:** move geonnax's box Fourier and vector bases into functax.basis ([#75](https://github.com/jejjohnson/functax/issues/75)) ([a0dc7f2](https://github.com/jejjohnson/functax/commit/a0dc7f2e6fb0b5375d7a395b383936f526ba8428)), closes [#19](https://github.com/jejjohnson/functax/issues/19)
* **basis:** move geonnax's Fourier features into functax.basis.features ([#70](https://github.com/jejjohnson/functax/issues/70)) ([29e3ac9](https://github.com/jejjohnson/functax/commit/29e3ac96630f6821de603705a0e6fc729c12294e))
* **basis:** move geonnax's Legendre and sphere bases into functax.basis ([#73](https://github.com/jejjohnson/functax/issues/73)) ([de9177b](https://github.com/jejjohnson/functax/commit/de9177bd176726330b9ace0edc63d2aa07562113)), closes [#19](https://github.com/jejjohnson/functax/issues/19)
* **basis:** move geonnax's Slepian bases into functax.basis.slepian ([#74](https://github.com/jejjohnson/functax/issues/74)) ([9c3c542](https://github.com/jejjohnson/functax/commit/9c3c542bee234aa8576db894a5698ed9a0fdb983)), closes [#19](https://github.com/jejjohnson/functax/issues/19)
* **geometry:** move geonnax's sphere grids, icosphere and frames into functax.geometry ([#71](https://github.com/jejjohnson/functax/issues/71)) ([f3b9752](https://github.com/jejjohnson/functax/commit/f3b9752369fa8f6fd7a28f76e438e731a80e7b2b)), closes [#20](https://github.com/jejjohnson/functax/issues/20)

## [0.0.2](https://github.com/jejjohnson/functax/compare/v0.0.1...v0.0.2) (2026-11-09)


### Features

* **geometry:** add affine raster maths on any array namespace ([#53](https://github.com/jejjohnson/functax/issues/53)) ([b34ac0a](https://github.com/jejjohnson/functax/commit/b34ac0ab5cd2f47af165bc40dfb3bca722bc5d6e))
* **geometry:** add CRS-free axes, grids and point sets ([#51](https://github.com/jejjohnson/functax/issues/51)) ([73de6f6](https://github.com/jejjohnson/functax/commit/73de6f634cc7f826d550ed789955d6e522ab76fc))
* **geometry:** add the sphere and chord, geodesic and pairwise distances ([#54](https://github.com/jejjohnson/functax/issues/54)) ([94fd28b](https://github.com/jejjohnson/functax/commit/94fd28ba4d9e6df3607116c56f5bd37350d4d28d))
* **interp:** add 1-D cubic splines, PCHIP, Akima and Steffen, with NonlinearPlan.linearize ([#63](https://github.com/jejjohnson/functax/issues/63)) ([d6320bb](https://github.com/jejjohnson/functax/commit/d6320bbdc4aec37c1d4748c89719bb6a2e7105ef))
* **interp:** add DerivativePlan and exact derivatives in the target coordinates ([#60](https://github.com/jejjohnson/functax/issues/60)) ([00fe9bb](https://github.com/jejjohnson/functax/commit/00fe9bbc8ae2c5d70e24e271792fd2d72d3deaf0))
* **interp:** add GaussianPlan and the Brownian-bridge variance of linear interpolation ([#66](https://github.com/jejjohnson/functax/issues/66)) ([80153f2](https://github.com/jejjohnson/functax/commit/80153f2b8918df89661a7720c32457cca98a927d)), closes [#31](https://github.com/jejjohnson/functax/issues/31)
* **interp:** add Interpolant for moving targets, read inside the trace ([#62](https://github.com/jejjohnson/functax/issues/62)) ([be767b9](https://github.com/jejjohnson/functax/commit/be767b98a02cefa7d60754708da4cbaad333af0f))
* **interp:** add Keys cubic convolution and B-splines of order 0 to 5 ([#58](https://github.com/jejjohnson/functax/issues/58)) ([e973300](https://github.com/jejjohnson/functax/commit/e9733006c94776d18556d657c9f84bbd81297c45))
* **interp:** add locate and the outside, missing and boundary policies ([#56](https://github.com/jejjohnson/functax/issues/56)) ([a04c1bf](https://github.com/jejjohnson/functax/commit/a04c1bf04fc8a793d4aabdb6423a684b1f8f3538))
* **interp:** add locate_curvilinear and curvilinear sources for Nearest and Linear ([#67](https://github.com/jejjohnson/functax/issues/67)) ([f37cc1b](https://github.com/jejjohnson/functax/commit/f37cc1b01c75dbf93ed100d6fb28e110d0d52ba1)), closes [#32](https://github.com/jejjohnson/functax/issues/32)
* **interp:** add plan composition, windows and the gaussx export ([#61](https://github.com/jejjohnson/functax/issues/61)) ([03e0954](https://github.com/jejjohnson/functax/commit/03e0954380a1884e44d30a360ba87b89aa05bb14)), closes [#30](https://github.com/jejjohnson/functax/issues/30)
* **interp:** add Scheme and Plan, with Nearest, Linear and Tensor on D-dimensional grids ([#57](https://github.com/jejjohnson/functax/issues/57)) ([1b31c8f](https://github.com/jejjohnson/functax/commit/1b31c8f6a321a8771f1c6d75e31ecbf60799cb86))
* **interp:** add Stencil, the sparse read-out H with its hand-written adjoint ([#55](https://github.com/jejjohnson/functax/issues/55)) ([e7eb8f9](https://github.com/jejjohnson/functax/commit/e7eb8f9423666a0f32fcda1aa5ac88611d823fcc))
* **interp:** add strict-JSON scheme configs, plan bytes and plan_key ([#68](https://github.com/jejjohnson/functax/issues/68)) ([23d0f61](https://github.com/jejjohnson/functax/commit/23d0f618f565fcbf32416e96b13dc7fd8cb13d3b))

## Changelog
