#include "internal/vector_store.hpp"

#include "qcx/response/refusals.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <system_error>
#include <utility>

namespace qcx::response::internal {
namespace {

constexpr std::uint64_t kMagic = 0x3153434556584351ULL; // "QCXVECS1" in memory order.
constexpr std::size_t kHeaderWords = 8;
constexpr std::uint64_t kHeaderBytes = kHeaderWords * sizeof(std::uint64_t);
constexpr std::string_view kCheckpointName = "checkpoint.txt";
constexpr std::string_view kCheckpointFormat = "qcx-excitation-subspace 1";

using Header = std::array<std::uint64_t, kHeaderWords>;

Header MakeHeader(std::uint64_t list, std::size_t index, const std::vector<double>& vector) {
    return {kMagic,
            list,
            index,
            vector.size(),
            HashBytes(vector.data(), vector.size() * sizeof(double)),
            0,
            0,
            0};
}

std::unexpected<qcx::Error> Unwritable(const std::filesystem::path& path) {
    return std::unexpected(qcx::Refuse(refusal::kSubspaceWriteFailed,
                                       "excitation solver: cannot write " + path.string()));
}

std::unexpected<qcx::Error> Damaged(const std::filesystem::path& path, const char* why) {
    return std::unexpected(
        qcx::Refuse(refusal::kSubspaceFileCorrupt,
                    "excitation solver: " + path.string() + " cannot be used: " + why));
}

} // namespace

std::uint64_t HashBytes(const void* data, std::size_t bytes, std::uint64_t seed) {
    const auto* byte = static_cast<const unsigned char*>(data);

    for (std::size_t index = 0; index < bytes; ++index)
    {
        seed = (seed ^ byte[index]) * 1099511628211ULL;
    }

    return seed;
}

// --- VectorList ---------------------------------------------------------------

VectorList::VectorList(VectorList&& other) noexcept :
    _store(std::exchange(other._store, nullptr)), _id(other._id),
    _size(std::exchange(other._size, 0)), _vectors(std::move(other._vectors)) {}

VectorList& VectorList::operator=(VectorList&& other) noexcept {
    if (this != &other)
    {
        Release();
        _store = std::exchange(other._store, nullptr);
        _id = other._id;
        _size = std::exchange(other._size, 0);
        _vectors = std::move(other._vectors);
    }

    return *this;
}

VectorList::~VectorList() {
    Release();
}

void VectorList::Release() noexcept {
    if (_store == nullptr)
    {
        return;
    }

    if (_store->UsesFiles())
    {
        _store->RemoveVectors(_id, _size);
    } else
    {
        _store->_work.memoryBytes -= _size * _store->_dimension * sizeof(double);
    }

    _vectors.clear();
    _size = 0;
    _store = nullptr;
}

qcx::Result<void> VectorList::Append(std::vector<double> vector) {
    if (_store->UsesFiles())
    {
        auto written = _store->WriteVector(_id, _size, vector);

        if (!written.has_value())
        {
            return written;
        }
    } else
    {
        _store->HoldMemory(_store->_dimension * sizeof(double));
        _vectors.push_back(std::move(vector));
    }

    ++_size;
    return {};
}

qcx::Result<const std::vector<double>*> VectorList::Read(std::size_t index,
                                                         std::vector<double>& buffer) const {
    if (index >= _size)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "excitation solver: a subspace vector was read past "
                                          "the end of its list"});
    }

    if (!_store->UsesFiles())
    {
        return &_vectors[index];
    }

    auto read = _store->ReadVector(_id, index, buffer);

    if (!read.has_value())
    {
        return std::unexpected(read.error());
    }

    return &buffer;
}

// --- WorkVectors --------------------------------------------------------------

WorkVectors::WorkVectors(VectorStore& store, std::size_t count) :
    _store(&store), _bytes(static_cast<std::uint64_t>(count) * store.Dimension() * sizeof(double)),
    _vectors(count, std::vector<double>(store.Dimension(), 0.0)) {
    _store->HoldMemory(_bytes);
}

WorkVectors::WorkVectors(WorkVectors&& other) noexcept :
    _store(std::exchange(other._store, nullptr)), _bytes(std::exchange(other._bytes, 0)),
    _vectors(std::move(other._vectors)) {}

WorkVectors& WorkVectors::operator=(WorkVectors&& other) noexcept {
    if (this != &other)
    {
        Release();
        _store = std::exchange(other._store, nullptr);
        _bytes = std::exchange(other._bytes, 0);
        _vectors = std::move(other._vectors);
    }

    return *this;
}

WorkVectors::~WorkVectors() {
    Release();
}

void WorkVectors::Release() noexcept {
    if (_store != nullptr)
    {
        _store->_work.memoryBytes -= _bytes;
        _store = nullptr;
    }
}

std::vector<double> WorkVectors::Take(std::size_t index) {
    const std::uint64_t bytes = _store->_dimension * sizeof(double);
    _bytes -= bytes;
    _store->_work.memoryBytes -= bytes;
    return std::move(_vectors[index]);
}

// --- VectorStore --------------------------------------------------------------

VectorStore::VectorStore(std::size_t dimension) : _dimension(dimension) {}

VectorStore::~VectorStore() {
    _found.reset();

    if (_madeDirectory)
    {
        std::error_code failure;
        std::filesystem::remove(_directory, failure); // Fails, as it should, unless empty.
    }
}

std::unique_ptr<VectorStore> VectorStore::InMemory(std::size_t dimension) {
    return std::unique_ptr<VectorStore>(new VectorStore(dimension));
}

qcx::Result<std::unique_ptr<VectorStore>> VectorStore::OnDisk(
    std::size_t dimension,
    const std::filesystem::path& directory,
    std::uint64_t diskLimitBytes,
    bool resume,
    std::string identity) {
    std::error_code failure;
    const bool made = std::filesystem::create_directories(directory, failure);

    if (failure || !std::filesystem::is_directory(directory, failure))
    {
        return Unwritable(directory);
    }

    std::unique_ptr<VectorStore> store(new VectorStore(dimension));
    store->_directory = directory;
    store->_madeDirectory = made;
    store->_diskLimit = diskLimitBytes;
    store->_identity = std::move(identity);
    const std::filesystem::path checkpoint = directory / kCheckpointName;

    if (std::filesystem::exists(checkpoint, failure))
    {
        if (!resume)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kSubspaceDirectoryOccupied,
                "excitation solver: " + checkpoint.string() +
                    " belongs to an unfinished solve; resume it, or give another directory"));
        }

        auto loaded = store->LoadCheckpoint();

        if (!loaded.has_value())
        {
            return std::unexpected(loaded.error());
        }
    }

    return store;
}

VectorList VectorStore::NewList() {
    VectorList list;
    list._store = this;
    list._id = _nextId++;
    return list;
}

std::optional<Checkpoint> VectorStore::TakeCheckpoint() {
    return std::exchange(_found, std::nullopt);
}

std::filesystem::path VectorStore::FileOf(std::uint64_t list, std::size_t index) const {
    return _directory / ("list" + std::to_string(list) + "-" + std::to_string(index) + ".vec");
}

void VectorStore::HoldMemory(std::uint64_t bytes) {
    _work.memoryBytes += bytes;
    _work.peakMemoryBytes = std::max(_work.peakMemoryBytes, _work.memoryBytes);
}

qcx::Result<void> VectorStore::WriteVector(std::uint64_t list,
                                           std::size_t index,
                                           const std::vector<double>& vector) {
    const std::uint64_t payload = vector.size() * sizeof(double);
    const std::uint64_t bytes = payload + kHeaderBytes;

    if (_diskLimit != 0 && _work.diskBytes + bytes > _diskLimit)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kSubspaceDiskLimit,
                        "excitation solver: the trial vectors need more than the " +
                            std::to_string(_diskLimit) + " bytes of disk they are allowed"));
    }

    const std::filesystem::path path = FileOf(list, index);
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    std::error_code failure;
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        const Header header = MakeHeader(list, index, vector);
        file.write(reinterpret_cast<const char*>(header.data()),
                   static_cast<std::streamsize>(kHeaderBytes));
        file.write(reinterpret_cast<const char*>(vector.data()),
                   static_cast<std::streamsize>(payload));
        file.close();

        if (!file)
        {
            std::filesystem::remove(temporary, failure);
            return Unwritable(path);
        }
    }

    std::filesystem::rename(temporary, path, failure);

    if (failure)
    {
        std::filesystem::remove(temporary, failure);
        return Unwritable(path);
    }

    ++_work.vectorsWritten;
    _work.bytesWritten += payload;
    _work.diskBytes += bytes;
    _work.peakDiskBytes = std::max(_work.peakDiskBytes, _work.diskBytes);
    return {};
}

qcx::Result<void> VectorStore::ReadVector(std::uint64_t list,
                                          std::size_t index,
                                          std::vector<double>& out) {
    const std::filesystem::path path = FileOf(list, index);
    std::ifstream file(path, std::ios::binary);
    const auto payload = static_cast<std::streamsize>(_dimension * sizeof(double));
    Header header{};
    out.resize(_dimension);

    if (!file.read(reinterpret_cast<char*>(header.data()),
                   static_cast<std::streamsize>(kHeaderBytes)) ||
        !file.read(reinterpret_cast<char*>(out.data()), payload))
    {
        return Damaged(path, "it is missing or too short");
    }

    if (header != MakeHeader(list, index, out))
    {
        return Damaged(path, "its header or checksum does not match its content");
    }

    ++_work.vectorsRead;
    _work.bytesRead += static_cast<std::uint64_t>(payload);
    return {};
}

void VectorStore::RemoveVectors(std::uint64_t list, std::size_t size) {
    std::size_t kept = 0; // Vectors the checkpoint still names.

    for (const NamedList& named : _named)
    {
        if (named.id == list)
        {
            kept = named.size;
            _retired.push_back(named);
        }
    }

    std::error_code failure;

    for (std::size_t index = kept; index < size; ++index)
    {
        if (std::filesystem::remove(FileOf(list, index), failure))
        {
            _work.diskBytes -= _dimension * sizeof(double) + kHeaderBytes;
        }
    }
}

qcx::Result<void> VectorStore::WriteCheckpoint(std::string_view state,
                                               const std::vector<const VectorList*>& lists) {
    if (!UsesFiles())
    {
        return {};
    }

    std::ostringstream text;
    text << kCheckpointFormat << '\n' << _identity << '\n' << _dimension << ' ' << lists.size();
    std::vector<NamedList> named;

    for (const VectorList* list : lists)
    {
        named.push_back({list->_id, list->_size});
        text << ' ' << list->_id << ' ' << list->_size;
    }

    text << '\n' << state << '\n';
    std::string content = text.str();
    content += std::to_string(HashBytes(content.data(), content.size())) + "\n";

    const std::filesystem::path path = _directory / kCheckpointName;
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    std::error_code failure;
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file << content;
        file.close();

        if (!file)
        {
            return Unwritable(path);
        }
    }

    std::filesystem::rename(temporary, path, failure);

    if (failure)
    {
        return Unwritable(path);
    }

    ++_work.checkpoints;
    _named = std::move(named);

    // The state that named the retired files is gone, and so may they.
    for (const NamedList& old : std::exchange(_retired, {}))
    {
        RemoveVectors(old.id, old.size);
    }

    return {};
}

qcx::Result<void> VectorStore::LoadCheckpoint() {
    const std::filesystem::path path = _directory / kCheckpointName;
    std::ifstream file(path, std::ios::binary);
    const std::string content((std::istreambuf_iterator<char>(file)),
                              std::istreambuf_iterator<char>());
    const std::size_t last =
        content.size() < 2 ? std::string::npos : content.rfind('\n', content.size() - 2);

    if (last == std::string::npos ||
        content.substr(last + 1) != std::to_string(HashBytes(content.data(), last + 1)) + "\n")
    {
        return Damaged(path, "its checksum does not match its content");
    }

    std::istringstream text(content.substr(0, last));
    std::string format;
    std::string identity;
    std::string layout;
    std::getline(text, format);
    std::getline(text, identity);
    std::getline(text, layout);

    if (format != kCheckpointFormat || identity != _identity)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kSubspaceCheckpointForeign,
                        "excitation solver: " + path.string() +
                            " was written by another calculation, or with other solver settings"));
    }

    std::istringstream fields(layout);
    std::size_t dimension = 0;
    std::size_t count = 0;
    fields >> dimension >> count;
    Checkpoint found;

    for (std::size_t entry = 0; entry < count && fields; ++entry)
    {
        VectorList list = NewList();
        fields >> list._id >> list._size;
        _nextId = std::max(_nextId, list._id + 1);
        _named.push_back({list._id, list._size});
        _work.diskBytes += list._size * (_dimension * sizeof(double) + kHeaderBytes);
        found.lists.push_back(std::move(list));
    }

    if (!fields || dimension != _dimension)
    {
        return Damaged(path, "its list of vectors is not complete");
    }

    _work.peakDiskBytes = _work.diskBytes;
    found.state.assign(std::istreambuf_iterator<char>(text), std::istreambuf_iterator<char>());
    _found = std::move(found);

    // Files that the checkpoint does not name were written after it.
    std::error_code failure;

    for (const auto& entry : std::filesystem::directory_iterator(_directory, failure))
    {
        const std::string name = entry.path().filename().string();
        bool known = name == kCheckpointName;

        for (const NamedList& named : _named)
        {
            for (std::size_t index = 0; index < named.size && !known; ++index)
            {
                known = entry.path().filename() == FileOf(named.id, index).filename();
            }
        }

        if (!known && name.starts_with("list") &&
            (name.ends_with(".vec") || name.ends_with(".vec.tmp")))
        {
            std::filesystem::remove(entry.path(), failure);
        }
    }

    return {};
}

void VectorStore::RemoveCheckpoint() {
    if (!UsesFiles())
    {
        return;
    }

    std::error_code failure;
    std::filesystem::remove(_directory / kCheckpointName, failure);
    _named.clear();

    for (const NamedList& old : std::exchange(_retired, {}))
    {
        RemoveVectors(old.id, old.size);
    }
}

} // namespace qcx::response::internal
