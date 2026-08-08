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

#include "neurogram_similiarity_index_measure.h"

#include <vector>

#include "amatrix.h"
#include "gtest/gtest.h"

namespace Visqol {
namespace {

// A deterministic pseudo-random matrix with dB-spectrogram-like values
// (splitmix64 noise).
AMatrix<double> TestMatrix(size_t rows, size_t cols, uint64_t seed) {
  uint64_t state = seed;
  AMatrix<double> m(rows, cols);
  double* data = m.MutableMemPtr();
  for (size_t i = 0; i < rows * cols; ++i) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    data[i] =
        static_cast<double>(state >> 11) / static_cast<double>(1ULL << 53) *
        45.0;
  }
  return m;
}

// The precomputed-convolution search fast path (SimilarityAtOffset) must be
// bit-identical to MeasurePatchSimilarity at every fully-inside offset,
// including the narrow patches that replicate one or both patch edges.
TEST(SimilarityAtOffsetTest, bit_exact_with_plain_path) {
  for (const auto& shape : std::vector<std::vector<size_t>>{
           // {rows, patch_width, spectrogram_cols}
           {32, 30, 97},
           {21, 20, 20},
           {32, 30, 30},
           {8, 3, 11},
           {8, 2, 11},
           {8, 1, 11},
           {8, 1, 1},
       }) {
    const size_t rows = shape[0], width = shape[1], cols = shape[2];
    const auto spectrogram = TestMatrix(rows, cols, 0x9E3779B97F4A7C15ULL);
    const auto ref_patch = TestMatrix(rows, width, 0xD1B54A32D192ED03ULL);

    NeurogramSimiliarityIndexMeasure measure;
    measure.PrecomputeDegSpectrogramSearch(spectrogram, width);
    measure.PrecomputeRefPatchSearch(ref_patch);

    for (size_t offset = 0; offset + width <= cols; ++offset) {
      const auto deg_patch =
          spectrogram.GetColumns(offset, offset + width - 1);
      const double expected =
          measure.MeasurePatchSimilarity(ref_patch, deg_patch).similarity;
      const double actual =
          measure.SimilarityAtOffset(ref_patch, spectrogram, offset);
      ASSERT_EQ(actual, expected)
          << "rows=" << rows << " width=" << width << " cols=" << cols
          << " offset=" << offset;
    }
  }
}

}  // namespace
}  // namespace Visqol
