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

#include <assert.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "convolution_2d.h"

namespace Visqol {

namespace {

// The distinct taps of the symmetric 3x3 Gaussian window (sigma 0.5) used for
// the local statistics: corner, edge, center.
constexpr Convolution2D<double>::Symmetric3x3 kNsimWindow = {
    0.0113033910173052, 0.0838251475442633, 0.619485845753726};

// out = a .* b, computed over the raw (column-major) buffers.
void PointWiseProductInto(const AMatrix<double>& a, const AMatrix<double>& b,
                          AMatrix<double>* out) {
  assert(a.NumRows() == b.NumRows() && a.NumCols() == b.NumCols());
  const size_t n = a.NumElements();
  const double* a_data = a.MemPtr();
  const double* b_data = b.MemPtr();
  double* out_data = out->MutableMemPtr();
  for (size_t i = 0; i < n; ++i) {
    out_data[i] = a_data[i] * b_data[i];
  }
}

}  // namespace

void RefPatchConv::Init(const ImagePatch& ref_patch) {
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, ref_patch, &mu_);
  AMatrix<double> sq(ref_patch.NumRows(), ref_patch.NumCols());
  PointWiseProductInto(ref_patch, ref_patch, &sq);
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, sq, &sigma_sq_);
  // Local variance: conv(ref .* ref) - conv(ref)^2.
  const size_t n = ref_patch.NumElements();
  const double* mu_data = mu_.MemPtr();
  double* sigma_data = sigma_sq_.MutableMemPtr();
  for (size_t i = 0; i < n; ++i) {
    sigma_data[i] -= mu_data[i] * mu_data[i];
  }
}

void DegSpectrogramConv::Init(const AMatrix<double>& spectrogram,
                              size_t patch_width) {
  assert(patch_width >= 1);
  patch_width_ = patch_width;
  const size_t rows = spectrogram.NumRows();
  const size_t cols = spectrogram.NumCols();

  // Whole-spectrogram convolutions, valid for patch-interior columns.
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, spectrogram, &mu_);
  AMatrix<double> sq(rows, cols);
  PointWiseProductInto(spectrogram, spectrogram, &sq);
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, sq, &sigma_sq_);
  {
    const size_t n = rows * cols;
    const double* mu_data = mu_.MemPtr();
    double* sigma_data = sigma_sq_.MutableMemPtr();
    for (size_t i = 0; i < n; ++i) {
      sigma_data[i] -= mu_data[i] * mu_data[i];
    }
  }

  // Boundary fix-ups for every fully-inside offset.
  const size_t num_offsets =
      cols >= patch_width ? cols - patch_width + 1 : 0;
  left_mu_.Resize(rows, num_offsets);
  left_sigma_sq_.Resize(rows, num_offsets);
  right_mu_.Resize(rows, num_offsets);
  right_sigma_sq_.Resize(rows, num_offsets);
  const double* spec_data = spectrogram.MemPtr();
  const double* sq_data = sq.MemPtr();
  double* left_mu_data = left_mu_.MutableMemPtr();
  double* left_sigma_data = left_sigma_sq_.MutableMemPtr();
  double* right_mu_data = right_mu_.MutableMemPtr();
  double* right_sigma_data = right_sigma_sq_.MutableMemPtr();
  if (patch_width == 1) {
    // A one-column patch's only column is both edges at once: it is
    // replicated on both sides, so its convolutions read [o, o, o].
    for (size_t o = 0; o < num_offsets; ++o) {
      Convolution2D<double>::ConvColumn(kNsimWindow, spec_data + o * rows,
                                        spec_data + o * rows,
                                        spec_data + o * rows,
                                        left_mu_data + o * rows, rows);
      Convolution2D<double>::ConvColumn(kNsimWindow, sq_data + o * rows,
                                        sq_data + o * rows,
                                        sq_data + o * rows,
                                        left_sigma_data + o * rows, rows);
      Convolution2D<double>::ConvColumn(kNsimWindow, spec_data + o * rows,
                                        spec_data + o * rows,
                                        spec_data + o * rows,
                                        right_mu_data + o * rows, rows);
      Convolution2D<double>::ConvColumn(kNsimWindow, sq_data + o * rows,
                                        sq_data + o * rows,
                                        sq_data + o * rows,
                                        right_sigma_data + o * rows, rows);
    }
  } else {
    for (size_t o = 0; o < num_offsets; ++o) {
      // A patch's first column sees source columns [o, o, o + 1]; its last
      // column sees [o + w - 2, o + w - 1, o + w - 1].
      const size_t last = o + patch_width - 1;
      Convolution2D<double>::ConvColumn(kNsimWindow, spec_data + o * rows,
                                        spec_data + o * rows,
                                        spec_data + (o + 1) * rows,
                                        left_mu_data + o * rows, rows);
      Convolution2D<double>::ConvColumn(kNsimWindow, sq_data + o * rows,
                                        sq_data + o * rows,
                                        sq_data + (o + 1) * rows,
                                        left_sigma_data + o * rows, rows);
      Convolution2D<double>::ConvColumn(kNsimWindow,
                                        spec_data + (last - 1) * rows,
                                        spec_data + last * rows,
                                        spec_data + last * rows,
                                        right_mu_data + o * rows, rows);
      Convolution2D<double>::ConvColumn(kNsimWindow, sq_data + (last - 1) * rows,
                                        sq_data + last * rows,
                                        sq_data + last * rows,
                                        right_sigma_data + o * rows, rows);
    }
  }
  // Local variances: conv(deg .* deg) - conv(deg)^2.
  for (size_t i = 0; i < num_offsets * rows; ++i) {
    left_sigma_data[i] -= left_mu_data[i] * left_mu_data[i];
    right_sigma_data[i] -= right_mu_data[i] * right_mu_data[i];
  }
}

void NeurogramSimiliarityIndexMeasure::PrecomputeDegSpectrogramSearch(
    const AMatrix<double>& deg_spectrogram, size_t patch_width) {
  deg_conv_.Init(deg_spectrogram, patch_width);
  search_product_.Resize(deg_spectrogram.NumRows(), patch_width);
  search_row_sums_.resize(deg_spectrogram.NumRows());
}

void NeurogramSimiliarityIndexMeasure::PrecomputeRefPatchSearch(
    const ImagePatch& ref_patch) {
  ref_conv_.Init(ref_patch);
}

double NeurogramSimiliarityIndexMeasure::SimilarityAtOffset(
    const ImagePatch& ref_patch, const AMatrix<double>& deg_spectrogram,
    size_t offset) const {
  const size_t rows = ref_patch.NumRows();
  const size_t width = deg_conv_.patch_width();
  assert(offset + width <= deg_spectrogram.NumCols());
  const double c1 = pow(0.01 * intensity_range_, 2);
  const double c3 = pow(0.03 * intensity_range_, 2) / 2.0;

  // conv(ref .* deg), the one convolution that changes per offset.
  double* product = search_product_.MutableMemPtr();
  const double* ref_data = ref_patch.MemPtr();
  const double* deg_data = deg_spectrogram.MemPtr();
  for (size_t c = 0; c < width; ++c) {
    const double* ref_col = ref_data + c * rows;
    const double* deg_col = deg_data + (offset + c) * rows;
    double* prod_col = product + c * rows;
    for (size_t r = 0; r < rows; ++r) {
      prod_col[r] = ref_col[r] * deg_col[r];
    }
  }
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, search_product_,
                                          &search_conv_);

  // The similarity map, reduced per row in the same order as
  // MeasurePatchSimilarity() (columns outer, then a mean of row means).
  std::fill(search_row_sums_.begin(), search_row_sums_.end(), 0.0);
  double* row_sums = search_row_sums_.data();
  const double* conv_rd = search_conv_.MemPtr();
  const double* ref_mu = ref_conv_.mu().MemPtr();
  const double* ref_sigma = ref_conv_.sigma_sq().MemPtr();
  for (size_t c = 0; c < width; ++c) {
    const double* mu_d_col;
    const double* sigma_d_col;
    if (c == 0) {
      mu_d_col = deg_conv_.left_mu().MemPtr() + offset * rows;
      sigma_d_col = deg_conv_.left_sigma_sq().MemPtr() + offset * rows;
    } else if (c == width - 1) {
      mu_d_col = deg_conv_.right_mu().MemPtr() + offset * rows;
      sigma_d_col = deg_conv_.right_sigma_sq().MemPtr() + offset * rows;
    } else {
      mu_d_col = deg_conv_.mu().MemPtr() + (offset + c) * rows;
      sigma_d_col = deg_conv_.sigma_sq().MemPtr() + (offset + c) * rows;
    }
    const double* mu_r_col = ref_mu + c * rows;
    const double* sigma_r_col = ref_sigma + c * rows;
    const double* conv_rd_col = conv_rd + c * rows;
    for (size_t r = 0; r < rows; ++r) {
      const double mu_r = mu_r_col[r];
      const double mu_d = mu_d_col[r];
      const double mu_r_mu_d = mu_r * mu_d;
      const double intensity =
          (2.0 * mu_r_mu_d + c1) / (mu_r * mu_r + mu_d * mu_d + c1);
      const double sigma_r_d = conv_rd_col[r] - mu_r_mu_d;
      const double sigma_prod = sigma_r_col[r] * sigma_d_col[r];
      // Negative variances can occur for silent patches due to precision.
      const double structure_denom =
          std::sqrt(std::max(sigma_prod, 0.0)) + c3;
      row_sums[r] += intensity * ((sigma_r_d + c3) / structure_denom);
    }
  }

  double freq_band_sum = 0.0;
  for (size_t r = 0; r < rows; ++r) {
    freq_band_sum += row_sums[r] / width;
  }
  return freq_band_sum / rows;
}

PatchSimilarityResult NeurogramSimiliarityIndexMeasure::MeasurePatchSimilarity(
    const ImagePatch& ref_patch, const ImagePatch& deg_patch) const {
  const double c1 = pow(0.01 * intensity_range_, 2);
  const double c3 = pow(0.03 * intensity_range_, 2) / 2.0;
  const size_t rows = ref_patch.NumRows();
  const size_t cols = ref_patch.NumCols();

  // The five convolutions. The three elementwise products share one buffer.
  AMatrix<double> product(rows, cols);
  AMatrix<double> mu_r(rows, cols);
  AMatrix<double> mu_d(rows, cols);
  AMatrix<double> conv_rr(rows, cols);
  AMatrix<double> conv_dd(rows, cols);
  AMatrix<double> conv_rd(rows, cols);
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, ref_patch, &mu_r);
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, deg_patch, &mu_d);
  PointWiseProductInto(ref_patch, ref_patch, &product);
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, product, &conv_rr);
  PointWiseProductInto(deg_patch, deg_patch, &product);
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, product, &conv_dd);
  PointWiseProductInto(ref_patch, deg_patch, &product);
  Convolution2D<double>::ConvWithBoundary(kNsimWindow, product, &conv_rd);

  // Each similarity cell needs only the five convolution values at the same
  // index, so the map is written over the cross-term buffer in place.
  const size_t n = rows * cols;
  const double* mu_r_data = mu_r.MemPtr();
  const double* mu_d_data = mu_d.MemPtr();
  const double* conv_rr_data = conv_rr.MemPtr();
  const double* conv_dd_data = conv_dd.MemPtr();
  double* sim_map = conv_rd.MutableMemPtr();
  for (size_t i = 0; i < n; ++i) {
    const double mu_r_mu_d = mu_r_data[i] * mu_d_data[i];
    const double intensity =
        (2.0 * mu_r_mu_d + c1) /
        (mu_r_data[i] * mu_r_data[i] + mu_d_data[i] * mu_d_data[i] + c1);
    const double sigma_r_sq = conv_rr_data[i] - mu_r_data[i] * mu_r_data[i];
    const double sigma_d_sq = conv_dd_data[i] - mu_d_data[i] * mu_d_data[i];
    const double sigma_r_d = sim_map[i] - mu_r_mu_d;
    // Negative variances can occur for silent patches due to precision.
    const double sigma_prod = sigma_r_sq * sigma_d_sq;
    const double structure_denom = std::sqrt(std::max(sigma_prod, 0.0)) + c3;
    const double structure = (sigma_r_d + c3) / structure_denom;
    sim_map[i] = intensity * structure;
  }

  // These three matrices correspond to the similarity_result.proto fields
  // such as fvnsim.
  auto freq_band_deg_energy = deg_patch.Mean(kDimension::ROW);
  auto freq_band_means = conv_rd.Mean(kDimension::ROW);
  auto freq_band_stddevs = conv_rd.StdDev(kDimension::ROW);

  double freq_band_sim_sum = 0;
  std::for_each(
      freq_band_means.begin(), freq_band_means.end(),
      [&](decltype(*freq_band_means.begin())& d) { freq_band_sim_sum += d; });
  auto mean_freq_band_means =
      freq_band_sim_sum / freq_band_means.NumRows();  // A.K.A. NSIM

  PatchSimilarityResult r;
  r.similarity = mean_freq_band_means;
  r.freq_band_deg_energy = std::move(freq_band_deg_energy);
  r.freq_band_means = std::move(freq_band_means);
  r.freq_band_stddevs = std::move(freq_band_stddevs);
  return r;
}
}  // namespace Visqol
