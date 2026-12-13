#include "disk_backend.hpp"

#include "qcx/tensorstore/refusals.hpp"

#if defined(QcxHasTensorstoreHdf5)
#include "qcx/tensorstore/hdf5_block_file.hpp"
#endif

#include <array>
#include <cstdio>
#include <string>

namespace qcx::tensorstore::internal {

namespace {

class RawBackend final : public DiskBackend {
public:
    RawBackend(ScratchDirectory& scratch, TensorId id) : _scratch(scratch), _id(std::move(id)) {}

    qcx::Result<void> Write(std::uint64_t key,
                            std::span<const std::uint32_t> extents,
                            std::span<const double> payload) override {
        return _scratch.WriteBlockFile(_id, key, extents, payload);
    }

    qcx::Result<void> Read(std::uint64_t key,
                           std::span<const std::uint32_t> extents,
                           std::span<double> out) const override {
        return _scratch.ReadBlockFile(_id, key, extents, out);
    }

    bool Exists(std::uint64_t) const override {
        return false;
    }

    void Remove(std::uint64_t key, std::uint64_t payloadBytes) noexcept override {
        _scratch.RemoveBlockFile(_id, key, payloadBytes);
    }

    std::uint64_t FileBytes(std::uint64_t payloadBytes) const noexcept override {
        return ScratchDirectory::kHeaderBytes + payloadBytes;
    }

    bool Persists() const noexcept override {
        return false;
    }

private:
    ScratchDirectory& _scratch;
    TensorId _id;
};

#if defined(QcxHasTensorstoreHdf5)

/// A block of rank r is stored as a 2-D dataset (first extent x the product
/// of the rest), with the full extents and the FNV-1a-64 checksum as attributes.
class Hdf5Backend final : public DiskBackend {
public:
    Hdf5Backend(Hdf5BlockFile file, TensorId id) : _file(std::move(file)), _id(std::move(id)) {}

    qcx::Result<void> Write(std::uint64_t key,
                            std::span<const std::uint32_t> extents,
                            std::span<const double> payload) override {
        const std::size_t rows = extents.front();
        const std::size_t columns = payload.size() / rows;
        std::array<DatasetAttribute, 2> attributes{
            DatasetAttribute{"rank", std::uint64_t{extents.size()}},
            DatasetAttribute{"extents", ExtentsText(extents)}};
        return _file.WriteDataset(
            Path(key),
            qcx::memory::DenseView<const double, 2>::RowMajor(payload.data(), {rows, columns}),
            attributes);
    }

    qcx::Result<void> Read(std::uint64_t key,
                           std::span<const std::uint32_t> extents,
                           std::span<double> out) const override {
        const std::size_t rows = extents.front();
        auto read = _file.ReadDataset(
            Path(key),
            qcx::memory::DenseView<double, 2>::RowMajor(out.data(), {rows, out.size() / rows}));

        if (!read)
        {
            return std::unexpected(Refuse(refusal::kBlockFileCorrupt, read.error().message));
        }

        return {};
    }

    bool Exists(std::uint64_t key) const override {
        return _file.HasDataset(Path(key));
    }

    void Remove(std::uint64_t, std::uint64_t) noexcept override {}

    std::uint64_t FileBytes(std::uint64_t payloadBytes) const noexcept override {
        return payloadBytes;
    }

    bool Persists() const noexcept override {
        return true;
    }

private:
    std::string Path(std::uint64_t key) const {
        std::array<char, 24> text{};
        std::snprintf(text.data(), text.size(), "%016llx", static_cast<unsigned long long>(key));
        return "/tensorstore/" + _id.Text() + "/" + text.data();
    }

    static std::string ExtentsText(std::span<const std::uint32_t> extents) {
        std::string text;

        for (std::uint32_t extent : extents)
        {
            text += (text.empty() ? "" : "x") + std::to_string(extent);
        }

        return text;
    }

    mutable Hdf5BlockFile _file;
    TensorId _id;
};

#endif

} // namespace

std::unique_ptr<DiskBackend> MakeRawBackend(ScratchDirectory& scratch, const TensorId& id) {
    return std::make_unique<RawBackend>(scratch, id);
}

qcx::Result<std::unique_ptr<DiskBackend>> MakeHdf5Backend(const std::filesystem::path& file,
                                                          const TensorId& id) {
#if defined(QcxHasTensorstoreHdf5)
    auto opened = Hdf5BlockFile::Open(file, Hdf5OpenMode::kReadWrite);

    if (!opened)
    {
        return std::unexpected(opened.error());
    }

    return std::unique_ptr<DiskBackend>(std::make_unique<Hdf5Backend>(std::move(*opened), id));
#else
    (void)file;
    return std::unexpected(Refuse(refusal::kHdf5WithoutIo, id.Text()));
#endif
}

} // namespace qcx::tensorstore::internal
