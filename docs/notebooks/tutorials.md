---
title: Between the samples
subtitle: "Fields, grids and bases with functax: 36 notebooks in nine parts"
short_title: Contents of the series
description: "The contents of the functax tutorials: 36 notebooks in 14 chapters and nine parts, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

A satellite sees a few thousand pixels, a float sends a profile every ten days, and a model stores a number per cell. The sea has a temperature everywhere in between. This series is about that in-between: how to read a field where nobody measured it, fit it with a few functions, move it to another grid, smooth it, and add it up, without losing what the numbers stood for. Every operation is a linear map with an exact adjoint, built once and applied many times, and every notebook runs it on a real problem, from a sea-surface-height map beside a coast to the methane leaving a plume. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 18 notebooks with a ★ are the core path, which goes from one field stored two ways to an emission rate from a satellite scene. It can be read alone and in order, and it needs no code that we don't have. If you only want regridding, Parts I, II and VI stand on their own.

**Who does what.** functax holds the geometry, the plans that read a field and send residuals back, the bases, the fits, the transforms, the filters and the weights. integrix adds the weights up, gridax and spectraldiffx take derivatives on grids, kernellib owns the kernels that kriging borrows, and the data carriers (rasters, xarray) belong to geotoolz. Each chapter has an *Under the hood* paragraph that says who does what in that chapter, and where another library already uses the same piece.

**What the letters mean.** [One table](#fx-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Where the details are.** The notebooks use an equation, show it working and then break it. The six [guides](../guide/quickstart.md) and the [API reference](https://jejjohnson.github.io/functax/reference/) hold the rest, and every chapter links the pages it builds on.

**Status.** *New* means the notebook has not been written. *Rework* means that a guide in these docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#fx-build-list) says what is missing. Every number under *Where it breaks* was measured with functax 0.0.18, on a small version of the system it names.

(fx-levels-roles)=
## Levels and roles

The whole series is one sentence: **hold a field as samples or as coefficients, and read it, fit it, transform it, smooth it, move it or add it up with a matrix you never write down.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what the applications of Part IX do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [1](#fx-ch1), [5](#fx-ch5), [10](#fx-ch10), [11](#fx-ch11) | a grid of sea surface temperature, a basis, a set of weights |
| verb | what is done? | [2](#fx-ch2) to [4](#fx-ch4), [6](#fx-ch6) to [9](#fx-ch9) | read, fit, transform, smooth, move |
| sentence | what does the whole thing do? | [12](#fx-ch12) to [14](#fx-ch14) | from altimeter tracks to a map of the currents |

Almost every chapter is a verb, because functax is a library of operations on one noun, a field on a grid. The adjectives sit inside the chapters, at the places where nature sets a rule: an ocean current that is divergence-free ([5.3](#fx-ch5)), or a methane inventory whose total must be kept ([9.1](#fx-ch9)).

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [2.1](#fx-ch2) is a noun (a plan), but what you call is `Linear`, a scheme that says how to read and builds the plan for you.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a grid, a plan or a transform | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒). Where a notebook uses several objects, the column gives the one that carries its idea.

(fx-contents)=
## Contents

The name in brackets is the [system](#fx-systems) the notebook runs on.

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Between the samples (36)        ★ = core path, ⚒ = needs new code
                              ├── I · A field is a function (4): what do the numbers stand for?
L2    noun                    │   └── 1  Samples and coefficients
L3  ◐ noun         structure  │       ├── ★ 1.1  The ocean has a temperature everywhere, the satellite saw 10,000 pixels: samples, the function behind them, and two ways to store it  [sea surface temperature]
L3  ○ noun         structure  │       ├── ★ 1.2  Where do the pixels sit? Axes, rasters, and a weather model's curved grid, with no CRS  [WRF winds]
L3  ○ noun         structure  │       ├──   1.3  Floats that drift, stations that don't: point sets, distances, padding and triangle meshes  [Argo floats]
L3  ○ noun         primitive  │       └──   1.4  A current has a direction: east-north-up frames and tangent vectors on a round planet  [ocean drifters]
                              ├── II · Read it anywhere (9): what is the field between the samples?
L2    verb                    │   ├── 2  Plans
L3  ◐ noun         strategy   │   │   ├── ★ 2.1  Read once, apply a thousand times: a plan, its adjoint, and the dot-product test  [sea-surface height beside a coast]
L3  ◐ adverb       strategy   │   │   ├── ★ 2.2  Off the edge and over the gap: policies, splines, and cubics that overshoot  [humidity profile]
L3  ◐ adverb       structure  │   │   ├──   2.3  Targets that move: an interpolant inside the time loop, composed and windowed plans, and your own scheme  [ocean drifters]
L3  ○ verb                    │   │   ├──   2.4  Read it backwards: which water level gives this discharge?  ⚒  [river rating curve]
L3  ○ adjective               │   │   └──   2.5  Over the pole, and no new highs: reads that cross the pole and a limiter  ⚒  [Arctic sea ice]
L2    verb                    │   ├── 3  Scattered data
L3  ◐ adverb       strategy   │   │   ├── ★ 3.1  Particles to a map: triangles, inverse distance, and binning as the adjoint of sampling  [particles to a concentration]
L3  ◐ noun phrase  strategy   │   │   └── ★ 3.2  A map with error bars: radial bases, kriging, and a plan read as a Gaussian  [rain gauges]
L2    verb                    │   └── 4  Slopes
L3  ○ noun         structure  │       ├──   4.1  The slope of the sea surface is the current: derivative plans and their adjoints  [sea-surface height]
L3  ○ verb         primitive  │       └── ★ 4.2  Gradient, divergence and curl of a field you can call, and an exact Laplacian against a stencil  [winds]
                              ├── III · Fit it (6): what are the coefficients?
L2    noun                    │   ├── 5  Bases
L3  ○ verb         primitive  │   │   ├── ★ 5.1  How many basis functions? Least squares, Galerkin projection and ringing  [CO₂ seasonal cycle]
L3  ○ noun         setup      │   │   ├──   5.2  Bases for a round planet and from the data: harmonics, needlets, Slepian, EOFs, graph and mesh modes  [sea surface temperature]
L3  ○ adjective    setup      │   │   ├──   5.3  A current that cannot pile up water: divergence-free and curl-free bases  [ocean currents]
L3  ○ noun         setup      │   │   └──   5.4  Bases with knobs: random Fourier, seasonal, radial and Gabor features  [wind forcing an ocean model]
L2    verb                    │   └── 6  A fit is an operator
L3  ◐ adverb       strategy   │       ├── ★ 6.1  Tracks to a map: a plan, a roughness penalty, and a solve that never builds a matrix  [along-track sea level]
L3  ○ verb         primitive  │       └──   6.2  How smooth? Choosing the weight by its gradient, and filling the gaps a cloud left, round the globe  [sea surface temperature]
                              ├── IV · Change the coordinates (4): what does the field look like as coefficients?
L2    verb                    │   └── 7  Transforms
L3  ○ verb         structure  │       ├── ★ 7.1  Analysis and synthesis: Chebyshev and Fourier transforms, and a series read as a plan  [temperature profile]
L3  ○ noun         structure  │       ├── ★ 7.2  A spectrum of the whole planet: spherical harmonics, band limits, and operators that turn diagonal  [surface temperature]
L3  ○ adjective    primitive  │       ├──   7.3  A tide gauge with gaps: the Fourier transform of scattered samples  [tide gauge]
L3  ○ noun         primitive  │       └──   7.4  When does El Niño ring? Wavelets in time and on a field  [Niño 3.4]
                              ├── V · Smooth it (3): how do you blur without bleeding onto land?
L2    verb                    │   └── 8  Filters
L3  ○ verb         primitive  │       ├── ★ 8.1  Smoothing up to a coast: Gaussian and box filters as normalised convolution  [sea surface temperature]
L3  ○ noun         structure  │       ├── ★ 8.2  The instrument blurs the scene: a filter plan, its adjoint, and a gradient through both  [methane point-spread function]
L3  ○ adverb       primitive  │       └──   8.3  Wide, banded, zero-phase or robust: Fourier, time and nonlinear filters  [sea level]
                              ├── VI · Move it (2): how do you change grids without losing water?
L2    verb                    │   └── 9  Transfer
L3  ◐ adjective    strategy   │       ├── ★ 9.1  Emissions live in cells, not at points: conservative remapping, up to a coast and off a swath  [methane emission inventory]
L3  ○ verb         setup      │       └──   9.2  Coarse and fine together: prolongation, restriction, and a two-grid solve  [streamfunction from vorticity]
                              ├── VII · Add it up (2): how much is in there?
L2    noun                    │   └── 10 Weights as data
L3  ◐ noun         setup      │       ├──   10.1 functax builds the weights, others sum them: rules on an interval and a sensor's band  [a sensor's spectral band]
L3  ◐ noun         primitive  │       └── ★ 10.2 Cells, transects and boundaries: areas no one should work out by hand, and the flux through a strait  [ocean strait]
                              ├── VIII · On a round planet (2): what changes on the sphere?
L2    noun                    │   └── 11 The sphere
L3  ◐ noun         primitive  │       ├── ★ 11.1 Which points, which weights? Point sets on the sphere, and kernels by chord distance  [Argo floats]
L3  ○ noun         setup      │       └──   11.2 A region, not the globe: polygons, masks, areas and Slepian bases  [Greenland ice]
                              └── IX · Put it to work (4): does it hold up on a real problem?
L1    sentence                    ├── 12 Atmosphere
L1  ◐ sentence     strategy       │   ├── ★ 12.1 Map the methane from one overpass: plan, adjoint, variational fit and integral  [methane plume]
L1  ○ sentence     setup          │   └── ★ 12.2 An emission rate from transects at any angle to the grid  [methane plume]
L1    sentence                    ├── 13 Ocean
L1  ○ sentence     strategy       │   └──   13.1 From altimeter tracks to a map of sea level, and on to the currents  [along-track sea level]
L1    sentence                    └── 14 Land
L1  ○ sentence     strategy           └──   14.1 From rain gauges to a catchment's total: kriging, a model grid, and a basin mask  [rain gauges]
```

(fx-systems)=
## The systems

Every example is something in nature that people really do map, regrid or add up. Each one is small enough to run in a notebook.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Sea surface temperature | a satellite map with clouds and coasts | gaps, land, and a grid that wraps round the globe |
| Sea-surface height and along-track sea level | an altimeter's tracks, and the map made from them | an observation operator, its adjoint, and currents from slopes |
| WRF winds, ocean drifters | a weather model's curved grid, and buoys carried by the flow | grids that aren't rectangles, and targets that move |
| Argo floats, rain gauges, tide gauge | profiles, stations and a record with holes | scattered samples in space and in time |
| Humidity profile, temperature profile | a sounding from the ground up | a sharp layer that a smooth curve overshoots |
| River rating curve, Arctic sea ice | a gauge's table of level against flow, and ice round the pole | reading a curve backwards, and a grid with a pole in it |
| CO₂ seasonal cycle, wind forcing | a decade of a monthly record, and the wind that drives an ocean model | bases that fit a trend, a cycle and a pattern in space |
| Surface temperature, Niño 3.4 | a global map, and a tropical index | spectra on a sphere and in time |
| Methane plume, its point-spread function and an emission inventory | a plume from one overpass, the blur of the instrument, and emissions on cells | fluxes, adjoints, and totals that must be kept |
| A sensor's band, ocean strait, Greenland ice | a response curve, a section across a channel, and a region of a sphere | weights on a line, on a curve and over a region |
| Streamfunction from vorticity | the flow of a basin from its spin | a coarse grid that helps a fine one |

(fx-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector, a bold capital is a matrix, and $D$ counts entries: $D_s$ coordinates and $D_z$ basis functions. Each chapter defines what it adds before its equations.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $\vect{s}$ | $(D_s,)$ | a place: a point in the plane, a height, a time, or a unit vector on the sphere |
| $x(\vect{s})$ | a number | the field: what the world holds at $\vect{s}$ |
| $N$, $\vect{x}$ | a number, $(N,)$ | how many samples the field is stored as, and the samples themselves, flattened row-major |
| $M$, $\vect{y}$ | a number, $(M,)$ | how many observations or targets there are, and their values |
| $\mat{H}$ | $(M, N)$ | the read-out: the linear map from the stored samples to the targets |
| $\mat{H}^\top$ | $(N, M)$ | its adjoint, which sends a residual at the targets back to the samples |
| $\vect{r}$ | $(M,)$ | a residual at the targets, such as $\mat{H} \vect{x} - \vect{y}$ |
| $\phi_d(\vect{s})$, $\gmat{\Phi}$ | a number, $(N, D_z)$ | one of $D_z$ basis functions, and their values at the samples |
| $\vect{z}$ | $(D_z,)$ | the coefficients of the field in a basis |
| $\vect{w}$, $\mat{W}$ | $(N,)$, $(N, N)$ | the weight of each sample, and the same weights on a diagonal |
| $\vect{m}$ | $(N,)$ | a mask, 1 where a sample counts and 0 where it doesn't |
| $\mat{I}$ | square | the identity matrix |

$\langle \vect{a}, \vect{b} \rangle = \vect{a}^\top \vect{b}$ is the dot product, $\odot$ multiplies entry by entry, $\Vert \cdot \Vert$ is the length of a vector, and $\mathcal{N}(\gvect{\mu}, \gmat{\Sigma})$ is a Gaussian with that mean and covariance.

(fx-course)=
## The series

**What it is.** Part I says what the numbers in a field stand for and where they sit. Parts II to VII each add one operation: read the field anywhere, fit its coefficients, change to coefficients and back, smooth it, move it to another grid, and add it up. Part VIII takes all of them to the sphere, and Part IX puts them together on three larger problems.

**The essence.** A field is a function, and the samples and the coefficients are two ways to hold it; every operation between them is a matrix you never write down, with a transpose you can trust.

**Objectives.** By the end of the series you can:

- store a field on any grid, as samples or as coefficients, and move between the two;
- read a field anywhere and send a misfit back to the grid with an exact adjoint;
- fit, smooth and transform a field without inventing values near a coast or a gap;
- move a field between grids and keep its total;
- add up a field over cells, curves and regions of a sphere;
- say, for each step, what would make it fail.

(fx-part-1)=
## Part I · A field is a function

*What do the numbers stand for?*

**What it is.** A map in memory is a list of numbers. This part says what each number stands for: a value at a point, or the weight of a function. It then pins down where the points sit, from a raster to a weather model's curved grid to floats that drift, and which way a vector points on a round planet.

**The essence.** Before you can operate on a field you have to know where its numbers live.

**Objectives.** By the end of the part you can:

- hold a field as samples or as coefficients;
- build a grid, a point set or a mesh without a CRS;
- turn an east-north-up vector into a vector in space and back.

(fx-ch1)=
### 1 · Samples and coefficients

**Level 2 · noun.** The samples, and the grid or points they sit on.

**ELI5.** A weather satellite takes a picture of the sea, but the picture is only a grid of little squares, each with one number. The sea doesn't stop between the squares. If you want the temperature at a ship, you have to know where each square sits on the Earth, and how to guess what lies between them. Some maps are not even squares: a weather model's grid bends to follow the Earth, and floats drift wherever the water takes them.

**What it is.** The first notebook holds one sea-surface-temperature field two ways, as samples on a grid and as coefficients of smooth functions, and moves between them. The second builds the places the samples sit: axes that wrap round in longitude, rasters given by six numbers, and the curved grid of a weather model, where a point is found by a search and a few Newton steps. The third does the same for points that don't sit on any grid, with distances in the plane and on the sphere and a triangle mesh. The fourth turns a current given as east and north into a vector in space, so that it can be added and differentiated anywhere on the globe.

**The essence.** A grid tells you where each number lives and how much of the world it stands for.

**Objectives.** By the end of the chapter you can:

- store a field as samples and as coefficients, and say what each costs;
- build an affine, rectilinear or curvilinear grid and find a point in it;
- pad a set of points to a fixed size, and pick a distance on the sphere;
- move a vector between east-north-up and Cartesian frames.

**Symbols.** $(a, b, c, d, e, f)$ are the six numbers of a raster's transform, and $(i, j)$ are a pixel's row and column in an $N_y$ by $N_x$ grid. $\lambda$ and $\varphi$ are longitude and latitude. $\gamma$ is the angle between two unit vectors $\vect{s}$ and $\vect{s}'$, both $(3,)$. $\vect{e}_E$, $\vect{e}_N$ and $\vect{e}_U$ are the east, north and up unit vectors at a place, each $(3,)$.

**Key equations**

- Two ways to hold one field: $x(\vect{s}) \approx \sum_{d=1}^{D_z} z_d \phi_d(\vect{s})$, or the samples $x_n = x(\vect{s}_n)$
- The centre of pixel $(i, j)$: $(a (j + \frac{1}{2}) + b (i + \frac{1}{2}) + c, d (j + \frac{1}{2}) + e (i + \frac{1}{2}) + f)$
- Row-major order: pixel $(i, j)$ is entry $n = i N_x + j$ of $\vect{x}$
- Distances on the sphere: the angle $\gamma = \arccos(\vect{s}^\top \vect{s}')$ and the chord $\Vert \vect{s} - \vect{s}' \Vert = 2 \sin(\gamma / 2)$
- A vector on the surface: $\vect{u} = u_E \vect{e}_E + u_N \vect{e}_N$, with $\vect{e}_E = (-\sin \lambda, \cos \lambda, 0)$

**Under the hood.** `functax.geometry` holds the grids and point sets as data, with no CRS: a reader reprojects first and builds the grid in the coordinates it will interpolate in. The affine kernels run on NumPy alone, so the base install has them. plumax finds points in WRF's curved grid with `locate_curvilinear` ([plumax `met/wrf.py`](https://github.com/jejjohnson/plumax/blob/main/src/plumax/met/_src/wrf.py)), and tracerax moves drifters with `enu_basis` and `tangent_to_cartesian`.

**Read more.** functax: [quickstart](../guide/quickstart.md), the [geometry API](https://jejjohnson.github.io/functax/reference/geometry/).

**Where it breaks.** Take a raster in UTM coordinates, five million metres north, and store it in single precision. `to_pixel` then puts a point up to 0.25 m from where it is, whatever the pixel size: 2.5% of a 10 m pixel, and half of a 0.5 m pixel.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | The ocean has a temperature everywhere, the satellite saw 10,000 pixels: samples, the function behind them, and two ways to store it | noun | `RectilinearGrid` (structure) | sea surface temperature | samples against coefficients, one field two ways, what each costs | rework, [quickstart](../guide/quickstart.md) |
| 1.2 ★ | Where do the pixels sit? Axes, rasters, and a weather model's curved grid, with no CRS | noun | `CurvilinearGrid` (structure) | WRF winds | axes that wrap, a raster in six numbers, a curved grid found by search and Newton steps, no CRS | new |
| 1.3 | Floats that drift, stations that don't: point sets, distances, padding and triangle meshes | noun | `Points` (structure) | Argo floats | points with padding, distances in the plane and on the sphere, a triangle mesh | new |
| 1.4 | A current has a direction: east-north-up frames and tangent vectors on a round planet | noun | `enu_basis` (primitive) | ocean drifters | east, north and up, vectors in space, a current on the globe | new |

(fx-part-2)=
## Part II · Read it anywhere

*What is the field between the samples?*

**What it is.** Most questions about a field are asked somewhere it wasn't measured: at a buoy, along a track, at a gauge. This part builds the read-out once, as a plan, and uses it on every field. It shows what to do off the edge of the grid and over a gap, when the samples are scattered, and when you need the slope rather than the value.

**The essence.** A plan is a matrix you never write down, and its transpose sends the misfit home.

**Objectives.** By the end of the part you can:

- read a gridded field at any set of points and check the adjoint;
- choose a scheme that doesn't overshoot, and say what happens at the edges;
- map scattered samples, with an error bar;
- read the slope of a field, on a grid or from a function.

(fx-ch2)=
### 2 · Plans

**Level 2 · verb.** Read the field anywhere, and send the misfit home.

**ELI5.** You have a temperature map, and a hundred buoys that say what the temperature really is. To compare them, you look up the map at each buoy: a little of this square, a little of that one. If the map is wrong, you want to know which squares to blame, so you send each buoy's complaint back to the squares it looked at, in the same shares. Doing the looking-up once and reusing it for every map saves a lot of time.

**What it is.** The first notebook builds a plan from a grid to a set of points, applies it to many fields at once, sends residuals back with its adjoint and checks the two against each other, using a sea-surface-height map next to a coast. The second chooses what happens off the edge of the grid and over missing values, and compares splines, which can overshoot, with monotone cubics, which can't, on a humidity profile with a sharp layer. The third reads a wind field at drifters that move every step, inside the time loop, and composes, windows and writes plans of its own. The fourth reads a rating curve backwards, from flow to water level, and the fifth reads across the pole of a longitude-latitude grid without inventing new highs.

**The essence.** Build the read-out once, then reuse it and its transpose.

**Objectives.** By the end of the chapter you can:

- build a plan, apply it to a batch and send a residual back;
- pass the dot-product test, and say why it matters;
- choose the edge and gap rules, and a scheme that keeps a profile positive;
- read a field at targets that move, under `jit` and `lax.scan`.

**Symbols.** $\mathcal{S}$ is the fit a scheme makes from the samples before reading them, such as a spline's coefficients, $(N,)$ to $(N,)$. $S$ is the number of samples each target reads, its taps. $q(z)$ is specific humidity in g/kg at height $z$ in metres.

**Key equations**

- A plan: $\vect{y} = \mat{H} \mathcal{S}(\vect{x})$, and $\mathcal{S}^\top \mat{H}^\top \vect{r}$ back when the fit $\mathcal{S}$ is linear
- The dot-product test: $\langle \mat{H} \vect{x}, \vect{r} \rangle = \langle \vect{x}, \mat{H}^\top \vect{r} \rangle$ for random $\vect{x}$ and $\vect{r}$
- One scheme per axis: row $k$ multiplies the weights of each axis, $H_{k, (j_1, j_2, \ldots)} = \prod_d (\mat{H}_d)_{k j_d}$, with $S = \prod_d S_d$ taps per target; only when the targets form a full grid of their own is this the Kronecker product $\mat{H}_1 \otimes \mat{H}_2 \otimes \ldots$
- A gap: with mask $\vect{m}$, row $k$ reads $\sum_j H_{kj} m_j x_j / \sum_j H_{kj} m_j$
- Two plans in a row: $(\mat{H}_2 \mat{H}_1)^\top = \mat{H}_1^\top \mat{H}_2^\top$

**Under the hood.** A scheme (`Linear`, `Cubic`, `BSpline`, `Pchip`) locates each target and computes its weights once, on the host, and the plan applies them under `jit`, `vmap` and `grad`. `Policies` names the edge and gap rules, and `scheme.fit` returns an `Interpolant` that locates inside the trace for targets that move. sesmax's altimetry operator is a `Linear` plan with `missing="renormalise"` for land ([sesmax experiment design](https://github.com/jejjohnson/sesmax/blob/main/docs/design/sesmax_experiment.md)), tracerax reads velocities at drifters with `Cubic` ([tracerax velocity](https://github.com/jejjohnson/tracerax/blob/main/docs/api/velocity.md)), and gauss_flows uses `Pchip` where a curve must not turn back ([gauss_flows spline CDF](https://github.com/jejjohnson/gauss_flows/blob/main/docs/notebooks/01_marginal_transforms/02_spline_cdf.ipynb)).

**Read more.** functax: [interpolation](../guide/interpolation.md), the [interpolation API](https://jejjohnson.github.io/functax/reference/interp/).

**Where it breaks.** Take a humidity profile that drops from 10.8 to 1.0 g/kg across the top of the boundary layer at 1 km. A cubic spline through the ten levels goes down to −0.27 g/kg near 2.5 km, which is negative water. `Pchip` and `Linear` both stay above 0.1 g/kg.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Read once, apply a thousand times: a plan, its adjoint, and the dot-product test | noun | `Linear` (strategy) | sea-surface height beside a coast | build once and apply many times, H and its transpose, the dot-product test, land by renormalising | rework, [interpolation](../guide/interpolation.md) |
| 2.2 ★ | Off the edge and over the gap: policies, splines, and cubics that overshoot | adverb | `Policies` (strategy) | humidity profile | off the edge, over a gap, splines that overshoot, monotone cubics | rework, [interpolation](../guide/interpolation.md) |
| 2.3 | Targets that move: an interpolant inside the time loop, composed and windowed plans, and your own scheme | adverb | `Interpolant` (structure) | ocean drifters | an interpolant inside the loop, plans in a row, a window, a scheme of your own | rework, [interpolation](../guide/interpolation.md) |
| 2.4 | Read it backwards: which water level gives this discharge? | verb | — | river rating curve | a monotone curve read backwards, from flow to level | new ⚒ |
| 2.5 | Over the pole, and no new highs: reads that cross the pole and a limiter | adjective | — | Arctic sea ice | across the pole of a lon-lat grid, a limiter, no new extremes | new ⚒ |

(fx-ch3)=
### 3 · Scattered data

**Level 2 · verb.** Grid scattered data, and say how far to trust the map.

**ELI5.** Rain gauges don't sit on a grid: they sit wherever someone put them. To draw a rain map you have to guess between them, and the guess should be less sure far from any gauge. Particles in a model are the other way round: thousands of dots that you want to turn into a map of how much stuff is in each square.

**What it is.** The first notebook maps scattered samples with triangles, inverse distances and bins, and shows that dropping particles into cells is the transpose of reading a grid at the particles. The second fits rain gauges with radial bases and kriging, and reads the kriging plan as a Gaussian, with a variance at every place and maps drawn from it.

**The essence.** Gridding is reading in reverse, and kriging says how much to trust the map.

**Objectives.** By the end of the chapter you can:

- grid scattered samples three ways, and say when each one is right;
- bin particles into cells, and check that it is the adjoint of sampling;
- krige with a nugget, and check the error bars against the truth.

**Symbols.** $d_j$ is the distance from a target to source $j$, and $p$ is the power of inverse distance. $k(\vect{s}, \vect{s}')$ is a covariance kernel, $\mat{K}$ its values between the sources, $(N, N)$, and $\vect{k}_*$ between the sources and one target, $(N,)$. $\sigma_\varepsilon^2$ is the nugget, the variance of each gauge's error, and $\sigma_*^2$ is the kriging variance at a target.

**Key equations**

- Inverse distance: $\hat{x}(\vect{s}_*) = \sum_j d_j^{-p} x_j / \sum_j d_j^{-p}$ over the nearest sources
- Binning is an adjoint: the sum in each cell is $\mat{H}_\mathrm{nn}^\top \vect{y}$ for the nearest-cell read-out $\mat{H}_\mathrm{nn}$, and the mean divides by $\mat{H}_\mathrm{nn}^\top \vect{1}$
- Simple kriging: $\hat{x}(\vect{s}_*) = \vect{k}_*^\top (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y}$
- Its variance: $\sigma_*^2 = k(\vect{s}_*, \vect{s}_*) - \vect{k}_*^\top (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{k}_*$

**Under the hood.** `Delaunay`, `InverseDistance` and `Binning` build their neighbours on the host with SciPy (the `scipy` extra) and apply under `jit`. `RBF` and `Kriging` solve their system with lineax, and a kriging plan is a `GaussianPlan` with `variance()` and `sample()`. kernellib passes its kernels to these plans ([kernellib geo](https://github.com/jejjohnson/kernellib/blob/main/docs/api/geo.md)), tracerax deposits particles with `Binning`, and geotoolz's xarray operators fill gaps with `InverseDistance` and `RBF` ([geotoolz interpolate](https://github.com/jejjohnson/geotoolz/blob/main/docs/xarray/api/interpolate.md)).

**Read more.** functax: [gridding](../guide/gridding.md).

**Where it breaks.** Take 60 rain gauges, each with an error of 2 mm/day, and krige them with no nugget. The map passes through every noisy gauge and swings between them: its error is 12 mm/day, and the truth falls inside its ±2σ band at only 9% of places. With the nugget set to the gauges' error, the map is off by 1.2 mm/day and the band holds the truth at 99% of places.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | Particles to a map: triangles, inverse distance, and binning as the adjoint of sampling | adverb | `Binning` (strategy) | particles to a concentration | triangles, inverse distance, bins, gridding as the transpose of sampling | rework, [gridding](../guide/gridding.md) |
| 3.2 ★ | A map with error bars: radial bases, kriging, and a plan read as a Gaussian | noun phrase | `Kriging` (strategy) | rain gauges | radial bases, kriging, the nugget, a variance and samples from the map | rework, [gridding](../guide/gridding.md) |

(fx-ch4)=
### 4 · Slopes

**Level 2 · verb.** Take the slope of a field.

**ELI5.** The sea surface isn't flat: it is a few tens of centimetres higher in some places than others, and the water flows round the bumps. To know the current you need the slope of the sea surface, not its height. A slope is easy to get wrong, because a small wobble in a map becomes a big wobble in its slope.

**What it is.** The first notebook reads the slope of a gridded field at points, as another plan built on the same taps, with its own adjoint, so that an observed slope can send its misfit back to the grid. The second differentiates a field given as a function, such as a fitted wind, to get its gradient, divergence, curl and Laplacian, and compares the exact Laplacian with a finite-difference stencil.

**The essence.** The slope of an interpolant is another read-out, as good as the interpolant it comes from.

**Objectives.** By the end of the chapter you can:

- read a slope at points, and send a misfit in the slope back to the grid;
- differentiate a field you can call, in the plane and on the sphere;
- check a stencil against an exact derivative.

**Symbols.** $\eta$ is sea-surface height in metres, $g$ is gravity and $f$ the Coriolis parameter, and $(u, v)$ is the geostrophic current. $\mat{H}'_c$ reads the slope along axis $c$, $(M, N)$.

**Key equations**

- A slope read-out: $\partial_c \hat{x}(\vect{s}_*) = \mat{H}'_c \mathcal{S}(\vect{x})$, with $[\mat{H}'_c]_{kj} = \partial_c \phi_j(\vect{s}_{*k})$ on the same taps
- Its adjoint: $\mathcal{S}^\top \mat{H}_c'^\top \vect{r}$
- The current from the slope: $u = -(g / f) \partial \eta / \partial s_2$ and $v = (g / f) \partial \eta / \partial s_1$, with $s_1$ east and $s_2$ north
- On a function: $\nabla x$, $\nabla \cdot \vect{u}$, $\partial_1 u_2 - \partial_2 u_1$ and $\nabla^2 x$, by automatic differentiation
- On the sphere: $\nabla_S x = (\mat{I} - \vect{s} \vect{s}^\top) \nabla x$

**Under the hood.** `plan.derivative(axis)` returns a `DerivativePlan` on the plan's own stencil. `functax.diffops` takes a callable field and returns its derivative as a callable, by JAX's automatic differentiation, one point at a time, with `jax.vmap` over points. Finite differences on a grid belong to gridax and spectraldiffx, and geoknowledge's operator course compares them with `diffops.laplacian` ([operators, chapter 2](https://github.com/jejjohnson/geoknowledge/blob/main/notebooks/courses/operators_ch02_differential_operators.py)).

**Read more.** functax: the [diffops API](https://jejjohnson.github.io/functax/reference/diffops/).

**Where it breaks.** Take an eddy 0.3 m high and 30 km wide on a 10 km grid, and read its slope at 3,000 points. A linear plan's slope jumps at every cell edge and is off by up to 25% of the largest slope. A cubic plan's slope is off by 3.6% at worst.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 | The slope of the sea surface is the current: derivative plans and their adjoints | noun | `DerivativePlan` (structure) | sea-surface height | the slope as a plan, its adjoint, currents from sea level | new |
| 4.2 ★ | Gradient, divergence and curl of a field you can call, and an exact Laplacian against a stencil | verb | `laplacian` (primitive) | winds | gradient, divergence, curl and Laplacian of a callable, on the plane and the sphere, a stencil checked | new |

(fx-part-3)=
## Part III · Fit it

*What are the coefficients?*

**What it is.** A field held as coefficients is short, smooth and easy to differentiate. This part chooses the functions, from waves and polynomials to harmonics on the sphere and patterns learned from data, and finds their coefficients, first by least squares and then by a fit that balances the data against roughness.

**The essence.** Pick functions that look like the field, and the coefficients do the rest.

**Objectives.** By the end of the part you can:

- choose a basis and say how many functions it needs;
- build a basis that obeys a physical constraint;
- fit a map from tracks or from a gappy image without building a matrix.

(fx-ch5)=
### 5 · Bases

**Level 2 · noun.** The functions a field is made of.

**ELI5.** A song can be written as a mix of pure notes, and a map can be written as a mix of simple patterns: waves, bumps and ripples. Pick the right patterns and a handful of numbers describe the whole map. Pick the wrong ones and you need hundreds, and the map wobbles where it should be flat.

**What it is.** The first notebook fits a decade of monthly CO₂, a trend and a seasonal cycle, with polynomials and waves, by least squares and by Galerkin projection, and shows how many functions it takes and where they ring. The second builds bases for the sphere and from the data: spherical harmonics, needlets, Slepian functions, EOFs, and the modes of a graph or a mesh. The third builds currents that can't pile up water, from a basis that is divergence-free by construction. The fourth gives the basis knobs: random Fourier features, seasonal harmonics, bumps with centres and widths, and Gabor atoms, used to describe the wind that forces an ocean model.

**The essence.** A basis is a choice about what the field is allowed to look like.

**Objectives.** By the end of the chapter you can:

- fit a basis by least squares and by projection, and choose its size;
- pick a basis for a sphere, a region or a dataset;
- build a constraint into the basis instead of the fit;
- tune the knobs of a parametrised basis.

**Symbols.** $L$ is the half-length of the interval the basis lives on, and the boundary condition (Dirichlet, zero at the ends; Neumann, flat at the ends) fixes which waves it holds. $\psi$ is a streamfunction, and $\vect{u} = \nabla^\perp \psi$ the current it makes, $(2,)$.

**Key equations**

- Least squares: $\hat{\vect{z}} = \mathrm{argmin}_{\vect{z}} \Vert \gmat{\Phi} \vect{z} - \vect{y} \Vert^2$, or with a ridge $(\gmat{\Phi}^\top \gmat{\Phi} + \alpha \mat{I}) \hat{\vect{z}} = \gmat{\Phi}^\top \vect{y}$
- Galerkin projection: $\hat{\vect{z}} = (\gmat{\Phi}^\top \mat{W} \gmat{\Phi})^{-1} \gmat{\Phi}^\top \mat{W} \vect{y}$ with quadrature weights $\mat{W}$
- Laplacian eigenfunctions on $[-L, L]$: $\phi_k(s) \propto \sin(k \pi (s + L) / 2L)$, zero at both ends (Dirichlet), or $\phi_k(s) \propto \cos(k \pi (s + L) / 2L)$, flat at both ends (Neumann)
- A current with no divergence: $\vect{u} = (-\partial \psi / \partial s_2, \partial \psi / \partial s_1)$, so $\nabla \cdot \vect{u} = 0$ for every coefficient
- Random Fourier features: $\phi_d(\vect{s}) = \sqrt{2 / D_z} \cos(\gvect{\omega}_d^\top \vect{s} + b_d)$, with $\gvect{\omega}_d$ drawn from the kernel's spectral density

**Under the hood.** `functax.basis` returns the design matrix $\gmat{\Phi}$ and, where there is one, its eigenvalues; `functax.project` fits it. sesmax builds its forcing from these bases, Fourier, Gabor, radial and divergence-free in space and seasonal in time ([sesmax parameter design](https://github.com/jejjohnson/sesmax/blob/main/docs/design/sesmax_param.md)), diagnostix computes EOFs with `eof_basis` ([diagnostix EOFs](https://github.com/jejjohnson/diagnostix/blob/main/docs/api/eofs.md)), and geonnax builds Slepian bases for methane on the sphere ([geonnax methane](https://github.com/jejjohnson/geonnax/blob/main/docs/guides/methane.md)).

**Read more.** functax: the [basis API](https://jejjohnson.github.io/functax/reference/basis/).

**Where it breaks.** Fit ten years of monthly CO₂, which rises 24 ppm with a 3 ppm seasonal cycle, with 40 sine waves that are zero at both ends. The basis can't follow the trend to the end of the record, and misses the last month by 7.9 ppm. Cosines, which are flat at the ends, miss by 0.45 ppm with the same 40 functions.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | How many basis functions? Least squares, Galerkin projection and ringing | verb | `least_squares` (primitive) | CO₂ seasonal cycle | least squares, Galerkin projection, how many functions, ringing at the ends | new |
| 5.2 | Bases for a round planet and from the data: harmonics, needlets, Slepian, EOFs, graph and mesh modes | noun | `real_spherical_harmonics` (setup) | sea surface temperature | harmonics, needlets, Slepian functions, EOFs, the modes of a graph or a mesh | new |
| 5.3 | A current that cannot pile up water: divergence-free and curl-free bases | adjective | `divfree_basis` (setup) | ocean currents | a streamfunction basis, currents with no divergence, a constraint built in | new |
| 5.4 | Bases with knobs: random Fourier, seasonal, radial and Gabor features | noun | `rff_forward` (setup) | wind forcing an ocean model | random Fourier features, seasonal harmonics, bumps and Gabor atoms with knobs | new |

(fx-ch6)=
### 6 · A fit is an operator

**Level 2 · verb.** Fit the smoothest field that agrees with the data.

**ELI5.** An altimeter flies along thin tracks, and you want a whole map. You could join the dots any way you like, so you ask for the smoothest map that stays close to the tracks. How smooth is a choice: too little and the map is noisy, too much and the eddies vanish. A cloud leaves a hole in a picture, and you fill it the same way: the smoothest patch that joins the edges of the hole.

**What it is.** The first notebook maps sea level from altimeter tracks by balancing a read-out against a roughness penalty, and solves it with conjugate gradients from the plan and its adjoint alone. The second picks the weight of the penalty by differentiating through the fit, and fills the holes that clouds leave in a sea-surface-temperature map, letting a hole across the dateline see both sides.

**The essence.** The map is the smoothest field that agrees with the data, and nothing in the solve needs the matrix.

**Objectives.** By the end of the chapter you can:

- set up a variational fit from a plan and a roughness;
- solve it matrix-free, and differentiate the answer with respect to its weight;
- fill gaps with a harmonic or a biharmonic patch, on a grid that wraps.

**Symbols.** $\mat{L}$ is a roughness, such as first differences, $(P, N)$ for $P$ differences, $\beta$ the weight on it, and $\mat{R}$ the observation error covariance, $(M, M)$. $\mat{A}$ is the normal matrix, $(N, N)$.

**Key equations**

- The fit: $\hat{\vect{x}} = \mathrm{argmin}_{\vect{x}} (\mat{H} \vect{x} - \vect{y})^\top \mat{R}^{-1} (\mat{H} \vect{x} - \vect{y}) + \beta \Vert \mat{L} \vect{x} \Vert^2$
- The normal equations: $\mat{A} \hat{\vect{x}} = \mat{H}^\top \mat{R}^{-1} \vect{y}$ with $\mat{A} = \mat{H}^\top \mat{R}^{-1} \mat{H} + \beta \mat{L}^\top \mat{L}$, which need only $\mat{H}$, $\mat{H}^\top$, $\mat{L}$ and $\mat{L}^\top$
- The derivative in the weight: $\partial \hat{\vect{x}} / \partial \beta = -\mat{A}^{-1} \mat{L}^\top \mat{L} \hat{\vect{x}}$, one more solve
- Filling a hole: $\nabla^2 x = 0$ (harmonic) or $\nabla^4 x = 0$ (biharmonic) on the missing pixels, with the observed pixels held fixed

**Under the hood.** `Variational` takes the plan and the roughness as lineax operators and solves by CG, and JAX differentiates the solve implicitly. `fill_gaps` solves on the hole only, with mirror edges or with an axis that wraps (`periodic=`). geotoolz fills raster and cube gaps with it ([geotoolz interpolate](https://github.com/jejjohnson/geotoolz/blob/main/docs/xarray/api/interpolate.md)), although its xarray operators still keep their own solver for global grids ([geotoolz#938](https://github.com/jejjohnson/geotoolz/issues/938)).

**Read more.** functax: [methane, stage 2](../guide/methane.md), the [project API](https://jejjohnson.github.io/functax/reference/project/).

**Where it breaks.** Take a global sea-surface-temperature map with a cloud from 348°E to 12°E, across the dateline, and fill it with the edges left open. Each half of the hole sees only its own side, and the fill is off by 0.85 °C at worst. With the longitude axis wrapped, the worst error drops to 0.55 °C.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | Tracks to a map: a plan, a roughness penalty, and a solve that never builds a matrix | adverb | `Variational` (strategy) | along-track sea level | a plan and a roughness, conjugate gradients, nothing built as a matrix | rework, [methane, stage 2](../guide/methane.md) |
| 6.2 | How smooth? Choosing the weight by its gradient, and filling the gaps a cloud left, round the globe | verb | `fill_gaps` (primitive) | sea surface temperature | the weight chosen by its gradient, harmonic and biharmonic fills, a grid that wraps | new |

(fx-part-4)=
## Part IV · Change the coordinates

*What does the field look like as coefficients?*

**What it is.** A transform moves a whole field from samples to coefficients and back in one go, built once for a grid. In the right basis, smoothing and differentiating become multiplying each coefficient by a number, and a spectrum says at a glance which scales hold the energy. This part does it on an interval, on the sphere, for samples that fall anywhere, and for signals whose rhythm changes in time.

**The essence.** Synthesis builds the field from its coefficients, analysis is its transpose in the right inner product, and many operators turn diagonal on the way.

**Objectives.** By the end of the part you can:

- transform a field to coefficients and back, and choose the band limit;
- read a spectrum on the sphere and in time;
- smooth or differentiate by scaling coefficients.

(fx-ch7)=
### 7 · Transforms

**Level 2 · verb.** Change to the coordinates where the operator is simple.

**ELI5.** A chord on a piano is a few notes played together, and you can hear which notes they are. A map of the whole planet can be split the same way, into a few big patterns and many small ones. Once you know how much of each pattern there is, smoothing the map is easy: turn the small ones down. And a rhythm that comes and goes, like El Niño, needs a way to say not just which notes, but when.

**What it is.** The first notebook transforms a temperature profile to Chebyshev coefficients and back, on Lobatto and Gauss nodes, and reads a series anywhere as a plan with an adjoint. The second does the same on the sphere with spherical harmonics, reads the spectrum of a global temperature map by degree, smooths it by scaling each degree, and splits it into scales with needlets. The third takes a tide gauge with gaps and gets its Fourier coefficients straight from the irregular samples. The fourth finds when El Niño rings in the Niño 3.4 index, with a continuous wavelet transform and its cone of influence, and extends the idea to a field.

**The essence.** Change to the basis where the operator is simple, do the simple thing, and change back.

**Objectives.** By the end of the chapter you can:

- transform to and from Chebyshev, Fourier and spherical-harmonic coefficients;
- choose the band limit a grid supports, and see what happens past it;
- turn smoothing into a multiplier on coefficients;
- find when a rhythm is present in a record, and where the edges spoil it.

**Symbols.** $T_k$ is the Chebyshev polynomial of degree $k$, and $K$ the highest degree kept. $Y_\ell^m$ is the real spherical harmonic of degree $\ell$ and order $m$, $\ell_\mathrm{max}$ the band limit, and $C_\ell$ the power at degree $\ell$. $\lambda_d$ is the eigenvalue of basis function $d$, and $f(\lambda)$ a function of it. $\psi$ is a mother wavelet and $W_n(a)$ the wavelet transform at time step $n$ and scale $a$.

**Key equations**

- Synthesis and analysis: $\vect{x} = \gmat{\Phi} \vect{z}$ and $\vect{z} = (\gmat{\Phi}^\top \mat{W} \gmat{\Phi})^{-1} \gmat{\Phi}^\top \mat{W} \vect{x}$; the first factor is the identity when the basis is orthonormal under $\mat{W}$, as spherical harmonics are on their grid, and a diagonal of norms for Chebyshev polynomials with the Chebyshev quadrature weights on their nodes
- A Chebyshev series: $x(t) = \sum_{k=0}^{K} z_k T_k(t)$ with $T_k(\cos \theta) = \cos k \theta$
- The power at degree $\ell$: $C_\ell = \frac{1}{2 \ell + 1} \sum_{m=-\ell}^{\ell} z_{\ell m}^2$
- An operator as a multiplier: $f(-\nabla^2) x = \sum_d f(\lambda_d) z_d \phi_d$, such as the smoother $f(\lambda) = (1 + \ell_s^2 \lambda)^{-1}$ with length $\ell_s$
- The wavelet transform: $W_n(a) = \sum_{n'} x_{n'} \sqrt{\Delta t / a} \overline{\psi}((n' - n) \Delta t / a)$

**Under the hood.** `ChebyshevTransform1D` and `SphericalHarmonicTransform` hold their synthesis and analysis matrices as constants for one grid, so a transform is two matrix products under `jit`. `nonuniform_rfft` weights the irregular samples before it sums, and `cwt` and `cone_of_influence` follow the usual wavelet recipe. spectraldiffx checks its Chebyshev grids against functax ([spectraldiffx parity tests](https://github.com/jejjohnson/spectraldiffx/blob/main/tests/test_functax_parity.py)), diagnostix computes wavelet spectra with `cwt` ([diagnostix spectra](https://github.com/jejjohnson/diagnostix/blob/main/docs/api/spectra.md)), and geonnax builds spherical layers on `SphericalHarmonicTransform`.

**Read more.** functax: the [transform API](https://jejjohnson.github.io/functax/reference/transform/).

**Where it breaks.** Analyse a field that holds one mode of degree 30 and one of degree 4, on a Gauss–Legendre grid built for $\ell_\mathrm{max} = 20$. The degree-30 mode doesn't vanish: it folds into the low degrees, adding false power equal to half that of the real degree-4 mode, and moves one coefficient by 0.35 when the true one is 0.5. The degree-4 mode alone comes back to $4 \times 10^{-16}$.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Analysis and synthesis: Chebyshev and Fourier transforms, and a series read as a plan | verb | `ChebyshevTransform1D` (structure) | temperature profile | synthesis and analysis, Lobatto and Gauss nodes, a series as a plan | new |
| 7.2 ★ | A spectrum of the whole planet: spherical harmonics, band limits, and operators that turn diagonal | noun | `SphericalHarmonicTransform` (structure) | surface temperature | analysis as a weighted transpose, the band limit, power by degree, smoothing as a multiplier, needlets | new |
| 7.3 | A tide gauge with gaps: the Fourier transform of scattered samples | adjective | `nonuniform_rfft` (primitive) | tide gauge | weights at irregular samples, gaps, truncation | new |
| 7.4 | When does El Niño ring? Wavelets in time and on a field | noun | `cwt` (primitive) | Niño 3.4 | mother wavelets, scale against period, the cone of influence, a field in scale and angle | new |

(fx-part-5)=
## Part V · Smooth it

*How do you blur without bleeding onto land?*

**What it is.** Smoothing is the most common thing done to a map, and the easiest to get wrong. This part smooths with masks and coasts, writes the smoothing as an operator with an exact adjoint for use inside a model, and covers the wide, banded, zero-phase and robust filters.

**The essence.** A filter is a weighted average, and near a coast or a gap the weights must be renormalised.

**Objectives.** By the end of the part you can:

- smooth a field up to a coast without pulling in land;
- put a filter inside a model and differentiate through it;
- choose a filter for a wide kernel, a band of scales, a time series or spikes.

(fx-ch8)=
### 8 · Filters

**Level 2 · verb.** Smooth, with weights that know about the coast.

**ELI5.** If you smudge a picture of the sea with your thumb, the land next to it gets smudged in too, and the sea near the coast turns the colour of land. A good smudge only mixes sea with sea. A camera blurs a scene in a known way, so if you know the blur you can ask which sharp scene would blur into the picture you got.

**What it is.** The first notebook smooths sea-surface temperature with Gaussian and box filters, matches SciPy, and keeps land out by normalised convolution. The second writes a point-spread function as a filter plan with its adjoint, and takes a gradient through it, as a methane retrieval must. The third covers wide kernels by FFT, band-pass filters by wavenumber, zero-phase filters in time and median and bilateral filters for spikes, on sea level.

**The essence.** Divide by the weight that landed on real data, and the coast stays sharp.

**Objectives.** By the end of the chapter you can:

- smooth with a mask and say what `min_weight` does;
- write a filter as a plan and check its adjoint;
- pick a filter by the scales it must keep and remove.

**Symbols.** $\vect{k}$ is a filter's taps and $\star$ correlation with them. $\mat{K}$ is the same filter as a matrix, $(N, N)$. $H(\omega)$ is a filter's response at frequency $\omega$.

**Key equations**

- A filter: $y_p = \sum_j k_j x_{p + j}$, whose adjoint in the interior is the same filter with the taps reversed
- Normalised convolution: $\vect{y} = (\vect{k} \star (\vect{m} \odot \vect{x})) / (\vect{k} \star \vect{m})$
- Its adjoint, as a plan: $\mat{B}_m \vect{x} = \mat{K} (\vect{m} \odot \vect{x}) / (\mat{K} \vect{m})$ and $\mat{B}_m^\top \vect{g} = \vect{m} \odot \mat{K}^\top (\vect{g} / (\mat{K} \vect{m}))$
- A multiplier: $\vect{y} = \mathcal{F}^{-1} (H(\vect{k}) \mathcal{F} \vect{x})$, keeping $k_\mathrm{lo} \le \Vert \vect{k} \Vert < k_\mathrm{hi}$ for a band-pass
- Forward then backward: the response becomes $\vert H(\omega) \vert^2$, with no phase shift

**Under the hood.** Each linear filter comes twice: as a function on NumPy or JAX arrays that matches SciPy (`gaussian_filter`, `box_filter`, `correlate1d`), and as a plan with a hand-written adjoint (`GaussianFilter`, `FilterPlan`) for use inside a differentiated model. The median, percentile and bilateral filters are nonlinear and have no plan. diagnostix uses `band_pass`; no other library uses the filter plans yet, so these notebooks are their first worked examples.

**Read more.** functax: the [filter API](https://jejjohnson.github.io/functax/reference/filter/).

**Where it breaks.** Smooth a sea-surface-temperature map by 3 cells with land set to 0 °C. The first ocean cell, truly at 19.0 °C, reads 10.8 °C, and the worst cell is off by 8.2 °C. With land as a mask the same cell reads 19.1 °C, and the worst error over the ocean is 0.10 °C.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | Smoothing up to a coast: Gaussian and box filters as normalised convolution | verb | `gaussian_filter` (primitive) | sea surface temperature | Gaussian and box filters, SciPy parity, normalised convolution, a coast kept sharp | new |
| 8.2 ★ | The instrument blurs the scene: a filter plan, its adjoint, and a gradient through both | noun | `GaussianFilter` (structure) | methane point-spread function | a filter as a plan, edges and masks break symmetry, a gradient through the adjoint | new |
| 8.3 | Wide, banded, zero-phase or robust: Fourier, time and nonlinear filters | adverb | `band_pass` (primitive) | sea level | FFT filters, band-pass by wavenumber, zero phase in time, median and bilateral | new |

(fx-part-6)=
## Part VI · Move it

*How do you change grids without losing water?*

**What it is.** A model's grid is never the grid of the data. This part moves a field from one grid to another so that its total is kept, from rectangles to curved cells to cells on the sphere, and then moves it between a coarse and a fine version of the same grid, so that each can help the other.

**The essence.** A density or a flux moves by overlaps of cells, not by values at points.

**Objectives.** By the end of the part you can:

- remap a field conservatively, up to a coast and off a swath;
- build restriction as the adjoint of prolongation;
- speed up a solve with a coarse grid.

(fx-ch9)=
### 9 · Transfer

**Level 2 · verb.** Move a density from one set of cells to another.

**ELI5.** An emissions map says how much gas comes out of each small square. To put it in a model with big squares, you can't just look at the middle of each big square: you would miss every chimney that isn't in the middle. You have to add up everything in the small squares that fall inside each big one. Going the other way, from big to small, and back again, should not create or lose any gas.

**What it is.** The first notebook moves a methane emission inventory from 0.1° to 1° cells with conservative weights, keeps the total, takes the mean over the ocean part of coastal cells, and remaps a satellite swath onto a lon-lat grid on the sphere. The second builds a coarse grid inside a fine one, makes restriction the adjoint of prolongation in the two grids' cell areas, and uses the coarse grid to speed up a Poisson solve for a basin's streamfunction.

**The essence.** Weight each source cell by how much of it lies in the target cell, and the total takes care of itself.

**Objectives.** By the end of the chapter you can:

- remap rectilinear, curvilinear and spherical cells conservatively;
- take a mean under a land mask, and say what the policies do;
- build a restriction that is the adjoint of a prolongation, and a two-grid correction.

**Symbols.** $c_j$ is source cell $j$ and $C_i$ target cell $i$, with areas $\vert c_j \vert$ and $\vert C_i \vert$. $\mat{P}$ is prolongation from the coarse grid to the fine one and $\mat{R}$ restriction back, with cell-area matrices $\mat{M}_h$ (fine) and $\mat{M}_H$ (coarse). $\mat{A}_h$ is the fine operator.

**Key equations**

- Conservative weights: $\hat{y}_i = \sum_j w_{ij} y_j$ with $w_{ij} = \vert c_j \cap C_i \vert / \vert C_i \vert$, so $\sum_i \vert C_i \vert \hat{y}_i = \sum_j \vert c_j \vert y_j$
- Overlaps on one axis: $\vert c_j \cap C_i \vert = \max(0, \min(e_{j+1}, E_{i+1}) - \max(e_j, E_i))$ for source edges $e$ and target edges $E$
- Restriction as an adjoint: $\mat{R} = \mat{M}_H^{-1} \mat{P}^\top \mat{M}_h$
- A two-grid correction: $\vect{x}_h \leftarrow \vect{x}_h + \mat{P} (\mat{R} \mat{A}_h \mat{P})^{-1} \mat{R} (\vect{b}_h - \mat{A}_h \vect{x}_h)$

**Under the hood.** `Conservative` takes per-axis overlaps on tensor grids, and clips polygons on the host for curvilinear and spherical cells. `functax.transfer` builds the nested grids and the transfers, and takes the fine operator as a lineax operator; the multigrid solvers themselves belong to gridax. geotoolz leaves conservative remapping out of its warp for now, and sesmax plans to use it, so these are its first worked examples.

**Read more.** functax: [regridding](../guide/regridding.md), the [transfer API](https://jejjohnson.github.io/functax/reference/transfer/).

**Where it breaks.** Move an inventory of 40 point sources from 0.1° to 1° cells by reading each 1° cell at its centre with a linear plan. Most chimneys sit away from the centres, and 77% of the emissions vanish. The conservative remap keeps the total to $10^{-15}$.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | Emissions live in cells, not at points: conservative remapping, up to a coast and off a swath | adjective | `Conservative` (strategy) | methane emission inventory | overlaps of cells, totals kept, a coastal mean, a swath onto a lon-lat grid | rework, [regridding](../guide/regridding.md) |
| 9.2 | Coarse and fine together: prolongation, restriction, and a two-grid solve | verb | `conservative_transfer` (setup) | streamfunction from vorticity | nested grids, restriction as the adjoint of prolongation, a coarse-grid correction | new |

(fx-part-7)=
## Part VII · Add it up

*How much is in there?*

**What it is.** Almost every answer is a total: the heat in a basin, the water through a strait, the methane in a scene. functax builds the weights that turn samples into a total, on intervals, on cells and on curves, and integrix adds them up. This part builds those weights and checks them.

**The essence.** The weights are data; get them right once, and every total is a dot product.

**Objectives.** By the end of the part you can:

- build a rule on an interval and say what it integrates exactly;
- weigh lon-lat cells by their true area;
- take the flux across a curve, with its normals.

(fx-ch10)=
### 10 · Weights as data

**Level 2 · noun.** The weights that turn samples into a total.

**ELI5.** On a map of the world, the squares near the poles look as big as the ones at the equator, but they are tiny. If you average the temperature by counting each square once, the cold, tiny squares get far too much say. A section across a strait works the same way: each piece of the line counts for its length, and only the water crossing the line counts, not the water running along it.

**What it is.** The first notebook builds rules on an interval, Gauss–Legendre, Clenshaw–Curtis, trapezoid and Simpson, says what each integrates exactly, and hands Simpson weights to a sensor's spectral band, as radiomax does. The second weighs the cells of a grid by their area, in the plane and on the sphere, and puts nodes, lengths and normals on a curve to take the flux of water through a strait.

**The essence.** A total is samples times weights, and the weights carry the geometry.

**Objectives.** By the end of the chapter you can:

- choose a rule for an interval, and pass its weights to another library;
- weigh a lon-lat grid by cell area, with its axes in the right order;
- put a rule on a curve and take a flux across it.

**Symbols.** $R$ is the radius of the sphere. $\Delta \lambda$ is a cell's width in longitude, and $\varphi_\pm$ its edges in latitude. $\Delta \ell_q$ is the length of piece $q$ of a curve, $\vect{n}_q$ its unit normal, $(2,)$, and $\vect{u}_q$ the velocity there, $(2,)$.

**Key equations**

- A rule: $\int x(s) \mathrm{d}s \approx \sum_q w_q x(s_q)$, and Gauss–Legendre with $Q$ nodes is exact for every polynomial of degree up to $2Q - 1$
- The area of a lon-lat cell: $\vert C \vert = R^2 \Delta \lambda (\sin \varphi_+ - \sin \varphi_-)$
- An area-weighted mean: $\bar{x} = \sum_n \vert C_n \vert x_n / \sum_n \vert C_n \vert$
- A flux across a curve: $\Phi \approx \sum_q \Delta \ell_q x_q (\vect{u}_q \cdot \vect{n}_q)$, with the normal on the left of the direction of travel

**Under the hood.** `functax.quad` returns a `Rule` of nodes and weights, `cell_area` gives the cell areas of a grid in its own shape, and `polyline` gives a `CurveRule` with lengths and normals; `trace_plan` reads a grid along it. integrix sums them ([integrix spatial integrals](https://github.com/jejjohnson/integrix/blob/main/docs/guide/spatial_integrals.md)), plumax takes its plume fluxes this way and checks them against a closed form to $4.5 \times 10^{-14}$ ([plumax source geometry](https://github.com/jejjohnson/plumax/blob/main/docs/design/source_geometry.md)), and radiomax passes Simpson weights as a band's weights ([radiomax radiometry](https://github.com/jejjohnson/radiomax/blob/main/docs/guide/radiometry_guide.md)).

**Read more.** functax: [quadrature](../guide/quadrature.md); integrix's series, [Add it up](https://jejjohnson.github.io/integrix/tutorials/), which sums these weights.

**Where it breaks.** Take the area-weighted mean of a 1° global temperature map, whose true value is 8.56 °C. With the grid built as (latitude, longitude) instead of (longitude, latitude), `cell_area` reads the longitudes as latitudes and clips every one past 90° to the pole. It raises no error: three quarters of the cells get no area, the areas add up to a quarter of the sphere, and the mean comes out at 4.10 °C, the same as counting every cell once. In the right order the mean is 8.56 °C.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 | functax builds the weights, others sum them: rules on an interval and a sensor's band | noun | `gauss_legendre` (setup) | a sensor's spectral band | Gauss–Legendre, Clenshaw–Curtis, trapezoid and Simpson, what each gets exactly right, weights handed on | rework, [quadrature](../guide/quadrature.md) |
| 10.2 ★ | Cells, transects and boundaries: areas no one should work out by hand, and the flux through a strait | noun | `cell_area` (primitive) | ocean strait | cell areas in the plane and on the sphere, axes in the right order, lengths and normals on a curve | rework, [quadrature](../guide/quadrature.md) |

(fx-part-8)=
## Part VIII · On a round planet

*What changes on the sphere?*

**What it is.** Most of the earlier parts work on the sphere once its points are unit vectors. This part gathers what is particular to it: point sets with their weights and the degree they integrate exactly, kernels that stay valid, and regions given by a coastline, with their areas, masks and bases.

**The essence.** On a sphere, measure distance by the chord and area by the polygon, and the flat-world tools carry over.

**Objectives.** By the end of the part you can:

- choose a point set on the sphere for its weights or its exactness;
- build a kernel that is a valid covariance on the sphere;
- mask a region, measure its area, and build a basis concentrated in it.

(fx-ch11)=
### 11 · The sphere

**Level 2 · noun.** A round planet, or a region of it.

**ELI5.** You can't flatten an orange peel without tearing it, so a map of the Earth always cheats somewhere. If you measure the distance between two floats along the surface, the maths of maps that people use on flat ground can break and give nonsense. And a region like Greenland is not a rectangle on any map, so you need its true outline to know how big it is.

**What it is.** The first notebook compares point sets on the sphere, Gauss–Legendre, HEALPix, Fibonacci and the icosphere, by their weights and what they integrate exactly, and kriges Argo floats with a kernel of chord distance. The second masks a region from its outline, measures its area, and builds Slepian functions concentrated in Greenland.

**The essence.** The chord is the safe distance on a sphere, and a region is a polygon with great-circle edges.

**Objectives.** By the end of the chapter you can:

- integrate over the sphere with a rule, and say what it gets exactly right;
- build kernels and neighbours by chord distance;
- mask a region, take its area and build its Slepian basis.

**Symbols.** $\gamma$ is the great-circle angle between two points, and $\ell$ a kernel's length in radians on the unit sphere. $\alpha_k$ are the interior angles of a polygon with $V$ vertices. $L$ is a band limit and $A$ the area of a region.

**Key equations**

- A rule on the sphere: $\int_{S^2} x \mathrm{d}\Omega \approx \sum_q w_q x(\vect{s}_q)$, with $\sum_q w_q = 4 \pi R^2$
- A kernel through the chord: $k(\vect{s}, \vect{s}') = \kappa(\Vert \vect{s} - \vect{s}' \Vert)$ is a valid covariance on the sphere whenever $\kappa$ is one in three dimensions
- The area of a polygon with great-circle edges: $R^2 (\sum_k \alpha_k - (V - 2) \pi)$
- The Shannon number: $(L + 1)^2 A / (4 \pi R^2)$ functions of band limit $L$ concentrate well in a region of area $A$

**Under the hood.** `functax.geometry` holds the point sets with their weights, and `chord_distance` and `geodesic_distance` take unit vectors; a `Points` set with `metric="chord"` makes neighbour searches agree with the kernel. `spherical_polygon_area` and `spherical_polygon_mask` read a region's outline, and `slepian_region_basis` builds its basis. kernellib builds its sphere and Slepian kernels on these ([kernellib geo](https://github.com/jejjohnson/kernellib/blob/main/docs/api/geo.md)), and geonnax its regional methane bases ([geonnax methane](https://github.com/jejjohnson/geonnax/blob/main/docs/guides/methane.md)).

**Read more.** functax: [quadrature, rules on the sphere](../guide/quadrature.md), the [geometry API](https://jejjohnson.github.io/functax/reference/geometry/).

**Where it breaks.** Build a Gaussian kernel of great-circle distance on 400 points spread over the sphere. With a length of 2 radians its smallest eigenvalue is −3.19, and at 1 radian it is −0.013, so it is not a covariance at all and a Cholesky solve fails. The same kernel of chord distance has no eigenvalue below $-4 \times 10^{-14}$, which is round-off.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 ★ | Which points, which weights? Point sets on the sphere, and kernels by chord distance | noun | `chord_distance` (primitive) | Argo floats | Gauss–Legendre, HEALPix, Fibonacci and the icosphere, chord against great circle, kriging on the sphere | rework, [quadrature](../guide/quadrature.md) |
| 11.2 | A region, not the globe: polygons, masks, areas and Slepian bases | noun | `slepian_region_basis` (setup) | Greenland ice | an outline as a mask and an area, concentration in a region, the Shannon number | new |

(fx-part-9)=
## Part IX · Put it to work

*Does it hold up on a real problem?*

**What it is.** Three problems, one each for the atmosphere, the ocean and the land, that need most of the earlier parts at once. Each one starts from raw samples and ends at a number someone would act on: an emission rate, a current, a catchment's rainfall.

**The essence.** Real problems chain the operations, and each link has to keep what the last one kept.

**Objectives.** By the end of the part you can:

- take a field from samples to a map to a total, with an adjoint at every step;
- say which step limits the answer;
- check the result against a quantity that must be conserved.

(fx-ch12)=
### 12 · Atmosphere

**Level 1 · sentence.** From one methane overpass to a mass and an emission rate.

**ELI5.** A satellite flies over a leak and sees a smudge of methane, with holes where clouds were. To say how much is leaking, you first draw the smudge properly, then add up how much gas crosses a line downwind of the leak each second. The line has to cross the plume square-on, or you count the same gas twice.

**What it is.** The first notebook reads a grid at the cloud-free pixels, checks the adjoint, maps the enhancement with a variational fit, and integrates it over cell areas. The second takes the flux across transects at any angle to the grid, with normals downwind, to get the emission rate.

**The essence.** Map, then integrate, and let the geometry, not the pixel grid, decide what crosses the line.

**Objectives.** By the end of the chapter you can:

- map a plume from cloud-free pixels and integrate its mass;
- take the flux across a transect at any angle, and say which way it points;
- estimate an emission rate from several transects.

**Symbols.** $\Omega(\vect{s})$ is the methane enhancement above each square metre, in kg m⁻², $\vect{u}$ the wind, $(2,)$, and $Q$ the emission rate in kg s⁻¹. $\tilde{\vect{x}}$ is the enhancement over the background on the grid, $(N,)$, and $\sigma_\varepsilon$ the noise of each pixel.

**Key equations**

- The pixels: $\vect{y} = \mat{H} \vect{x} + \gvect{\varepsilon}$ with $\gvect{\varepsilon} \sim \mathcal{N}(\vect{0}, \sigma_\varepsilon^2 \mat{I})$
- The map: $\hat{\tilde{\vect{x}}} = \mathrm{argmin}_{\tilde{\vect{x}}} \sigma_\varepsilon^{-2} \Vert \mat{H} \tilde{\vect{x}} - \tilde{\vect{y}} \Vert^2 + \beta \Vert \mat{L} \tilde{\vect{x}} \Vert^2$
- The mass: $\sum_n \vert C_n \vert \tilde{x}_n$
- The emission rate: $Q \approx \sum_q \Delta \ell_q \Omega_q (\vect{u}_q \cdot \vect{n}_q)$ across a transect downwind of the source

**Under the hood.** The plan, the fit and the weights are those of Parts II, III and VII, chained. plumax takes its fluxes with `trace_plan` and `polyline` ([plumax source geometry](https://github.com/jejjohnson/plumax/blob/main/docs/design/source_geometry.md)), and integrix sums the plume's mass and flux ([integrix spatial integrals](https://github.com/jejjohnson/integrix/blob/main/docs/guide/spatial_integrals.md)).

**Read more.** functax: [map methane from one overpass](../guide/methane.md).

**Where it breaks.** Put a steady plume of 1 kg/s in a 5 m/s wind, 45 m wide on 30 m pixels, and take the flux 1 km downwind. functax's trace gets 1.0000 kg/s with the wind along the grid and at 30° to it. A column of pixels times the wind speed gets 1.0000 at 0° but 1.1547 at 30°, 15% too high, because only the part of the wind that crosses the column carries gas across it. Walk the trace the wrong way and it gets −1.0000, because its normal points to the left.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | Map the methane from one overpass: plan, adjoint, variational fit and integral | sentence | `Variational` (strategy) | methane plume | cloud-free pixels, the adjoint test, the map and its mass | rework, [methane](../guide/methane.md) |
| 12.2 ★ | An emission rate from transects at any angle to the grid | sentence | `trace_plan` (setup) | methane plume | transects at any angle, normals downwind, which way the trace walks | new |

(fx-ch13)=
### 13 · Ocean

**Level 1 · sentence.** From altimeter tracks to a map of sea level, and on to the currents.

**ELI5.** An altimeter measures the height of the sea along thin tracks, and the currents follow the slopes of that surface. So you draw a map of the height between the tracks, then read its slopes. A noisy map has noisy slopes, so you smooth it first, but not so much that the eddies disappear.

**What it is.** The notebook maps sea level from along-track samples with a variational fit, reads the geostrophic current from the map's slope, and chooses the smoothing by the error in the current, not in the height.

**The essence.** A slope sharpens the noise you didn't remove, so smooth for the derivative, not for the map.

**Objectives.** By the end of the chapter you can:

- map sea level from tracks and check the adjoint of the track read-out;
- read geostrophic currents from the map;
- choose the smoothing by the quantity you need.

**Symbols.** $\eta$ is sea-surface height, $f$ the Coriolis parameter and $g$ gravity. $(u, v)$ is the geostrophic current.

**Key equations**

- The current: $u = -(g / f) \partial \eta / \partial s_2$ and $v = (g / f) \partial \eta / \partial s_1$, with $s_1$ east and $s_2$ north
- The map: the fit of [chapter 6](#fx-ch6) with $\mat{H}$ the read-out at the tracks

**Under the hood.** The read-out and the fit are those of chapters 2 and 6, the slope that of chapter 4, and the smoothing that of chapter 8. sesmax's altimetry experiment builds the same read-out, with land handled by `missing="renormalise"` ([sesmax experiment design](https://github.com/jejjohnson/sesmax/blob/main/docs/design/sesmax_experiment.md)).

**Read more.** functax: [interpolation](../guide/interpolation.md), the [project API](https://jejjohnson.github.io/functax/reference/project/).

**Where it breaks.** Take an eddy 0.4 m high on a 10 km map with 2 cm of noise, whose current peaks at 0.40 m/s. Read the current straight from the noisy map and it is off by 0.14 m/s on average. Smooth by 2 cells first and the error drops to 0.023 m/s; smooth by 4 cells and it rises again to 0.062 m/s, because the eddy itself is being smoothed away.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 | From altimeter tracks to a map of sea level, and on to the currents | sentence | `Variational` (strategy) | along-track sea level | tracks to a map, slopes to currents, smoothing for the derivative | new |

(fx-ch14)=
### 14 · Land

**Level 1 · sentence.** From rain gauges to a catchment's total.

**ELI5.** Rain gauges are scattered across the hills, and a river collects the rain from its whole catchment. To know how much water is coming, you draw a rain map from the gauges, put it on the model's grid without losing any rain, and add up only the part that falls inside the catchment's outline.

**What it is.** The notebook kriges rain gauges with a nugget, moves the map to a model grid conservatively, and totals it over a catchment given by its outline, with cell areas and a mask.

**The essence.** Each step keeps the total: the map holds its error bar, the remap its rain, and the mask its area.

**Objectives.** By the end of the chapter you can:

- go from gauges to a catchment's total, with an error bar;
- say how much each step changes the total;
- mask a catchment so that its area is right.

**Symbols.** $A$ is the catchment's true area, and $\hat{A}$ the area of the cells taken to be inside it.

**Key equations**

- The catchment's total: $\sum_n \vert C_n \vert m_n \hat{x}_n$, with $m_n$ the share of cell $n$ inside the outline
- Its area error: $(\hat{A} - A) / A$, with $\hat{A} = \sum_n \vert C_n \vert m_n$

**Under the hood.** Kriging from chapter 3, the conservative remap from chapter 9, cell areas from chapter 10 and the outline's mask and area from chapter 11. A mask by cell centres is a 0 or a 1; the share of a cell inside a polygon needs a polygon cover, which functax keeps private today ([functax#231](https://github.com/jejjohnson/functax/issues/231)).

**Read more.** functax: [gridding](../guide/gridding.md), [regridding](../guide/regridding.md).

**Where it breaks.** Take a catchment of 2,418 km² on a 0.25° grid and count the cells whose centres fall inside it. Depending on where the grid falls, the area comes out 9.6% too small or 35.6% too large. For a catchment of 38,700 km² the same count is off by 1.7%, so the smaller the basin, the more a mask by centres costs.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 | From rain gauges to a catchment's total: kriging, a model grid, and a basin mask | sentence | `Kriging` (strategy) | rain gauges | gauges to a map with an error bar, a model grid, a catchment by its outline | new |

(fx-left-out)=
## What this page leaves out

- **Derivatives of gridded fields** by finite differences, finite volumes or spectral methods belong to gridax and spectraldiffx; functax differentiates its own interpolants and functions you can call.
- **Summing a rule, adaptive quadrature and time stepping** belong to integrix and its series, [Add it up](https://jejjohnson.github.io/integrix/tutorials/).
- **Kernels, spectral densities and variograms** belong to kernellib; functax takes a kernel as a callable.
- **Priors on the coefficients and Bayesian regression on features** are the start of the Bayesian neural network series, which picks up the bases of Part III.
- **Learned bases and neural operators** belong to geonnax.
- **The CRS, reprojection and the data carriers** (rasters, xarray) belong to geotoolz; functax's geometry has no CRS.
- **Optimal interpolation and 3DVar with a prior covariance** belong to vardax; Part III's fit puts a roughness where they put a covariance.

(fx-build-list)=
## What has to be built first

Two notebooks need code that functax doesn't have yet.

- **2.4, reading a curve backwards**: the inverse of the monotone 1-D interpolants ([functax#190](https://github.com/jejjohnson/functax/issues/190)) and a monotone rational-quadratic scheme with a closed-form inverse ([functax#191](https://github.com/jejjohnson/functax/issues/191)).
- **2.5, over the pole**: reads that cross the pole of a lon-lat grid ([functax#227](https://github.com/jejjohnson/functax/issues/227)) and a limiter that keeps new extremes out of reads in two and three dimensions ([functax#228](https://github.com/jejjohnson/functax/issues/228)).

The notebooks also meet these, and say so where they do:

- **Known bugs.** Cubic and B-spline plans from an `AffineGrid` raise `IndexError` ([functax#178](https://github.com/jejjohnson/functax/issues/178)), so 1.2 and 2.2 build rasters as a `RectilinearGrid`. Spherical conservative remapping builds its cells in single precision unless 64-bit is on ([functax#177](https://github.com/jejjohnson/functax/issues/177)), so every notebook turns it on first. `cell_area` accepts a grid with its axes swapped (chapter 10, [functax#229](https://github.com/jejjohnson/functax/issues/229)), and `InverseDistance` fails on an empty set of targets ([functax#230](https://github.com/jejjohnson/functax/issues/230)).
- **Not in functax.** A hat basis in time ([functax#179](https://github.com/jejjohnson/functax/issues/179)), a public polygon cover for the share of a cell inside a region (chapter 14, [functax#231](https://github.com/jejjohnson/functax/issues/231)), a per-cell variance from binning ([functax#232](https://github.com/jejjohnson/functax/issues/232)), second-order conservative remapping, conservative remapping between unstructured cells, a fast spherical-harmonic transform on grids other than Gauss–Legendre, and a vector spherical-harmonic transform.

(fx-written)=
## Where the written pages go

Each notebook goes in `docs/notebooks/<part>/` and replaces its row's status with a link. The guides stay where they are until their notebooks are written, and then point to them.
