// Copyright 2019 Google LLC, Andrew Hines
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "convolution_2d.h"

#include <assert.h>

#include "amatrix.h"

namespace Visqol {

template <class T>
typename Convolution2D<T>::Symmetric3x3 Convolution2D<T>::MakeSymmetric3x3(
    const AMatrix<T>& window) {
  assert(window.NumRows() == 3 && window.NumCols() == 3);
  // Column-major: corner at (0, 0), edge at (1, 0), center at (1, 1).
  return Symmetric3x3{window(0), window(1), window(4)};
}

template <class T>
void Convolution2D<T>::ConvColumn(const Symmetric3x3& window, const T* left,
                                  const T* mid, const T* right, T* out,
                                  size_t rows) {
  assert(rows > 0);
  // The window is symmetric, so the four corner taps and four edge taps are
  // each factored into a single multiply.
  const auto cell = [&](size_t above, size_t row, size_t below) {
    T sum = mid[row] * window.center;
    sum += ((left[above] + left[below]) + (right[above] + right[below])) *
           window.corner;
    sum += ((left[row] + right[row]) + (mid[above] + mid[below])) * window.edge;
    return sum;
  };
  out[0] = cell(0, 0, rows > 1 ? 1 : 0);
  for (size_t row = 1; row + 1 < rows; ++row) {
    out[row] = cell(row - 1, row, row + 1);
  }
  if (rows > 1) {
    out[rows - 1] = cell(rows - 2, rows - 1, rows - 1);
  }
}

template <class T>
void Convolution2D<T>::ConvWithBoundary(const Symmetric3x3& window,
                                        const AMatrix<T>& input,
                                        AMatrix<T>* out) {
  const size_t rows = input.NumRows();
  const size_t cols = input.NumCols();
  out->Resize(rows, cols);
  // Column-major storage: column c starts at c * rows.
  const T* data = input.MemPtr();
  T* out_data = out->MutableMemPtr();
  for (size_t c = 0; c < cols; ++c) {
    const T* mid = data + c * rows;
    const T* left = data + (c > 0 ? c - 1 : c) * rows;
    const T* right = data + (c + 1 < cols ? c + 1 : c) * rows;
    ConvColumn(window, left, mid, right, out_data + c * rows, rows);
  }
}

template <class T>
AMatrix<T> Convolution2D<T>::Valid2DConvWithBoundary(
    const AMatrix<T>& fir_filter, AMatrix<T> input_matrix) {
  AMatrix<T> out;
  ConvWithBoundary(MakeSymmetric3x3(fir_filter), input_matrix, &out);
  return out;
}

template class Convolution2D<double>;
}  // namespace Visqol
