/*
 * Copyright 2019 Google LLC, Andrew Hines
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef VISQOL_INCLUDE_CONVOLUTION_2D_H
#define VISQOL_INCLUDE_CONVOLUTION_2D_H

#include <cstddef>

#include "amatrix.h"

namespace Visqol {

/**
 * Performs the "valid" 3x3 2D convolution with an edge-replicated boundary
 * that NSIM uses for its local patch statistics, so the output has the
 * input's dimensions.
 *
 * The boundary is virtual: instead of copying the input into a padded
 * matrix, callers express column replication by repeating column pointers
 * and the kernel handles row replication. The window must be diagonally
 * symmetric (corner taps equal, edge taps equal) - the NSIM Gaussian window
 * is - which lets the nine taps be evaluated as three multiplies.
 */
template <class T>
class Convolution2D {
 public:
  /**
   * The three distinct taps of a symmetric 3x3 window.
   */
  struct Symmetric3x3 {
    T corner;
    T edge;
    T center;
  };

  /**
   * Extracts the taps of a symmetric 3x3 window matrix.
   *
   * @param window A 3x3 matrix whose corner taps are equal and whose edge
   *    taps are equal.
   *
   * @return The three distinct taps.
   */
  static Symmetric3x3 MakeSymmetric3x3(const AMatrix<T>& window);

  /**
   * Computes one output column of the boundary convolution, given the
   * column's three source columns. Column replication is expressed by
   * passing the same pointer twice; row replication is handled internally.
   *
   * @param window The symmetric 3x3 window taps.
   * @param left The column to the left of `mid` (or `mid` itself at the
   *    left edge).
   * @param mid The source column.
   * @param right The column to the right of `mid` (or `mid` itself at the
   *    right edge).
   * @param out Output array of `rows` values; every cell is overwritten.
   * @param rows The column length.
   */
  static void ConvColumn(const Symmetric3x3& window, const T* left,
                         const T* mid, const T* right, T* out, size_t rows);

  /**
   * Computes the whole-matrix convolution into `out`, which is resized to
   * the input's dimensions.
   *
   * @param window The symmetric 3x3 window taps.
   * @param input The matrix to convolve.
   * @param out The resulting convolution.
   */
  static void ConvWithBoundary(const Symmetric3x3& window,
                               const AMatrix<T>& input, AMatrix<T>* out);

  /**
   * Convenience wrapper around ConvWithBoundary() that returns the result.
   *
   * @param fir_filter A symmetric 3x3 matrix functioning as a finite impulse
   *    response filter.
   * @param input_matrix The matrix to convolve.
   *
   * @return The resulting 'valid' 2d convolution.
   */
  static AMatrix<T> Valid2DConvWithBoundary(const AMatrix<T>& fir_filter,
                                            AMatrix<T> input_matrix);
};
}  // namespace Visqol

#endif  // VISQOL_INCLUDE_CONVOLUTION_2D_H
