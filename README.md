[![build](https://github.com/TRIQS/cthyb/workflows/build/badge.svg)](https://github.com/TRIQS/cthyb/actions?query=workflow%3Abuild)

## TRIQS continuous-time hybridization-expansion solver

Copyright (C) 2014, P. Seth, I. Krivenko, M. Ferrero and O. Parcollet \
Copyright (C) 2017, H. U.R. Strand, N. Wentzell \
Copyright (C) 2018, The Simons Foundation

### Documentation

For documentation and installation instructions see [triqs.github.io/cthyb](https://triqs.github.io/cthyb).

### Isolated improved-estimator build

This worktree installs as `triqs_cthyb_ie` by default, including its Python
package, C++ library, headers, CMake package, and environment files.  A
drop-in `triqs_cthyb` build remains available with
`-DCTHYB_INSTALL_NAME=triqs_cthyb`, but it must use a separate install prefix.
The two variants can coexist in one TRIQS environment and exchange the
existing HDF format; version 1 supports importing them in separate Python
processes only.

### License

This application is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the Free
Software Foundation, either version 3 of the License, or (at your option) any
later version (see http://www.gnu.org/licenses/).

It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

## Support

<picture>
  <source media="(prefers-color-scheme: dark)" width="20%" srcset="doc/_static/CCQ-dark.png">
  <img alt="Flatiron Center for Computational Quantum Physics logo." width="20%" src="doc/_static/CCQ.png">
</picture>

TRIQS/cthyb is supported by the Flatiron Institute, a division of the Simons Foundation.
