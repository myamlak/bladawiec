#pragma once

/// \file
/// The HDF5 seam: one file, one 2-D float64 dataset per block at a path the
/// caller names, with typed attributes. Present only in a build with
/// QCX_ENABLE_IO (QcxHasTensorstoreHdf5); HighFive and HDF5 stay PRIVATE to
/// qcx-tensorstore, so no HDF5 type reaches this header.
///
/// TWO USERS, ONE INTERFACE. The kHdf5 storage class names its datasets
/// `/tensorstore/<tensor id>/<block key>`. storage's chunked RI datasets
/// (`/integrals/ao/eri/ri_tensor_chunks/{index}` with their range, checksum
/// and engine-version attributes) can be written through the same calls with
/// their own paths and attributes, which is the Phase 7 move: SaveRiTensorChunk
/// and LoadRiTensorChunk keep their signatures, and their bodies call this
/// class instead of storage/src/hdf5_util.cpp. No caller moves.

#if defined(QcxHasTensorstoreHdf5)

#include "qcx/error.hpp"
#include "qcx/memory/dense_view.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace qcx::tensorstore {

/// One scalar attribute of a dataset.
/// \ingroup qcx-tensorstore
struct DatasetAttribute {
    std::string name; ///< The attribute name.
    std::variant<std::uint64_t, double, std::string> value; ///< Its value.
};

/// How a file is opened.
/// \ingroup qcx-tensorstore
enum class Hdf5OpenMode : std::uint8_t {
    kReadOnly, ///< The file must exist.
    kReadWrite, ///< Created when missing.
};

/// An open HDF5 file of block datasets. Every HighFive exception is caught at
/// this boundary and returned as kIOError.
/// \ingroup qcx-tensorstore
class Hdf5BlockFile {
public:
    /// Opens (or creates) the file.
    /// \param path The file.
    /// \param mode Read-only or read-write.
    /// \returns The file, or kIOError.
    static qcx::Result<Hdf5BlockFile> Open(const std::filesystem::path& path, Hdf5OpenMode mode);

    /// Writes (creates or replaces) a dataset from a row-major or strided matrix.
    /// \param datasetPath Absolute path; intermediate groups are created.
    /// \param matrix The rows x columns values.
    /// \param attributes Scalar attributes written with it.
    /// \returns Success, or kIOError.
    qcx::Result<void> WriteDataset(std::string_view datasetPath,
                                   qcx::memory::DenseView<const double, 2> matrix,
                                   std::span<const DatasetAttribute> attributes = {});

    /// Reads a dataset whose shape must equal out's extents.
    /// \param datasetPath The dataset.
    /// \param out The destination.
    /// \returns Success, or kInvalidArgument on a shape mismatch, kIOError.
    qcx::Result<void> ReadDataset(std::string_view datasetPath,
                                  qcx::memory::DenseView<double, 2> out) const;

    /// A dataset's shape.
    /// \param datasetPath The dataset.
    /// \returns {rows, columns}, or kIOError when absent or not 2-D.
    qcx::Result<std::array<std::size_t, 2>> DatasetShape(std::string_view datasetPath) const;

    /// A dataset's attributes.
    /// \param datasetPath The dataset.
    /// \returns The attributes, or kIOError.
    qcx::Result<std::vector<DatasetAttribute>> ReadAttributes(std::string_view datasetPath) const;

    /// Whether a dataset exists.
    /// \param datasetPath The dataset.
    /// \returns The answer (false on any error).
    bool HasDataset(std::string_view datasetPath) const noexcept;

    /// Removes a dataset's link (the space is reclaimed by h5repack, not here).
    /// \param datasetPath The dataset.
    /// \returns Success, or kIOError.
    qcx::Result<void> RemoveDataset(std::string_view datasetPath);

    /// Flushes the file to the OS.
    /// \returns Success, or kIOError.
    qcx::Result<void> Flush();

    /// Closes the file.
    ~Hdf5BlockFile();
    /// Move construction.
    /// \param other Source.
    Hdf5BlockFile(Hdf5BlockFile&& other) noexcept;
    /// Move assignment.
    /// \param other Source.
    /// \returns This file.
    Hdf5BlockFile& operator=(Hdf5BlockFile&& other) noexcept;

private:
    struct State;
    explicit Hdf5BlockFile(std::unique_ptr<State> state) noexcept;
    std::unique_ptr<State> _state;
};

} // namespace qcx::tensorstore

#endif
