#include "qcx/tensorstore/hdf5_block_file.hpp"

#include <highfive/H5File.hpp>
#include <string>
#include <utility>
#include <vector>

namespace qcx::tensorstore {

namespace {

qcx::Error IoError(std::string_view what, const std::exception& error) {
    return qcx::Error{qcx::ErrorCode::kIOError, std::string{what} + ": " + error.what()};
}

/// The parent group path of a dataset path ("/a/b/c" -> "/a/b").
std::string ParentOf(std::string_view path) {
    const auto slash = path.rfind('/');
    return slash == 0 || slash == std::string_view::npos ? std::string{"/"}
                                                         : std::string{path.substr(0, slash)};
}

} // namespace

struct Hdf5BlockFile::State {
    explicit State(HighFive::File opened) : file(std::move(opened)) {}

    HighFive::File file;
};

Hdf5BlockFile::Hdf5BlockFile(std::unique_ptr<State> state) noexcept : _state(std::move(state)) {}

Hdf5BlockFile::~Hdf5BlockFile() = default;
Hdf5BlockFile::Hdf5BlockFile(Hdf5BlockFile&& other) noexcept = default;
Hdf5BlockFile& Hdf5BlockFile::operator=(Hdf5BlockFile&& other) noexcept = default;

qcx::Result<Hdf5BlockFile> Hdf5BlockFile::Open(const std::filesystem::path& path,
                                               Hdf5OpenMode mode) {
    try
    {
        const auto flags = mode == Hdf5OpenMode::kReadOnly
                               ? HighFive::File::ReadOnly
                               : HighFive::File::ReadWrite | HighFive::File::Create;
        return Hdf5BlockFile{std::make_unique<State>(HighFive::File(path.string(), flags))};
    } catch (const std::exception& error)
    { return std::unexpected(IoError(path.string(), error)); }
}

qcx::Result<void> Hdf5BlockFile::WriteDataset(std::string_view datasetPath,
                                              qcx::memory::DenseView<const double, 2> matrix,
                                              std::span<const DatasetAttribute> attributes) {
    try
    {
        std::vector<double> rowMajor(matrix.Size());
        qcx::memory::CopyView(
            matrix, qcx::memory::DenseView<double, 2>::RowMajor(rowMajor.data(), matrix.Extents()));
        const std::string path{datasetPath};

        if (_state->file.exist(path))
        {
            _state->file.unlink(path);
        }

        const std::string parent = ParentOf(path);

        if (parent != "/" && !_state->file.exist(parent))
        {
            _state->file.createGroup(parent, true);
        }

        HighFive::DataSet dataSet = _state->file.createDataSet<double>(
            path, HighFive::DataSpace({matrix.Extent(0), matrix.Extent(1)}));
        dataSet.write_raw(rowMajor.data());

        for (const DatasetAttribute& attribute : attributes)
        {
            std::visit([&](const auto& value) { dataSet.createAttribute(attribute.name, value); },
                       attribute.value);
        }

        return {};
    } catch (const std::exception& error)
    { return std::unexpected(IoError(datasetPath, error)); }
}

qcx::Result<void> Hdf5BlockFile::ReadDataset(std::string_view datasetPath,
                                             qcx::memory::DenseView<double, 2> out) const {
    auto shape = DatasetShape(datasetPath);

    if (!shape)
    {
        return std::unexpected(shape.error());
    }

    if ((*shape)[0] != out.Extent(0) || (*shape)[1] != out.Extent(1))
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          std::string{datasetPath} + ": shape mismatch"});
    }

    try
    {
        std::vector<double> rowMajor(out.Size());
        _state->file.getDataSet(std::string{datasetPath}).read_raw(rowMajor.data());
        qcx::memory::CopyView(
            qcx::memory::DenseView<const double, 2>::RowMajor(rowMajor.data(), out.Extents()), out);
        return {};
    } catch (const std::exception& error)
    { return std::unexpected(IoError(datasetPath, error)); }
}

qcx::Result<std::array<std::size_t, 2>> Hdf5BlockFile::DatasetShape(
    std::string_view datasetPath) const {
    try
    {
        const auto dims = _state->file.getDataSet(std::string{datasetPath}).getDimensions();

        if (dims.size() != 2)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kIOError, std::string{datasetPath} + ": not 2-D"});
        }

        return std::array<std::size_t, 2>{dims[0], dims[1]};
    } catch (const std::exception& error)
    { return std::unexpected(IoError(datasetPath, error)); }
}

qcx::Result<std::vector<DatasetAttribute>> Hdf5BlockFile::ReadAttributes(
    std::string_view datasetPath) const {
    try
    {
        const HighFive::DataSet dataSet = _state->file.getDataSet(std::string{datasetPath});
        std::vector<DatasetAttribute> attributes;

        for (const std::string& name : dataSet.listAttributeNames())
        {
            const HighFive::Attribute attribute = dataSet.getAttribute(name);
            const HighFive::DataType type = attribute.getDataType();

            if (type.getClass() == HighFive::DataTypeClass::Float)
            {
                attributes.push_back({name, attribute.read<double>()});
            } else if (type.getClass() == HighFive::DataTypeClass::String)
            {
                attributes.push_back({name, attribute.read<std::string>()});
            } else
            {
                attributes.push_back({name, attribute.read<std::uint64_t>()});
            }
        }

        return attributes;
    } catch (const std::exception& error)
    { return std::unexpected(IoError(datasetPath, error)); }
}

bool Hdf5BlockFile::HasDataset(std::string_view datasetPath) const noexcept {
    try
    { return _state->file.exist(std::string{datasetPath}); } catch (const std::exception&)
    { return false; }
}

qcx::Result<void> Hdf5BlockFile::RemoveDataset(std::string_view datasetPath) {
    try
    {
        _state->file.unlink(std::string{datasetPath});
        return {};
    } catch (const std::exception& error)
    { return std::unexpected(IoError(datasetPath, error)); }
}

qcx::Result<void> Hdf5BlockFile::Flush() {
    try
    {
        _state->file.flush();
        return {};
    } catch (const std::exception& error)
    { return std::unexpected(IoError("flush", error)); }
}

} // namespace qcx::tensorstore
