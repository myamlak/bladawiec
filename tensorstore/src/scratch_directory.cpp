#include "qcx/tensorstore/scratch_directory.hpp"

#include "qcx/tensorstore/refusals.hpp"
#include "test_hooks.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace qcx::tensorstore {

namespace internal {

namespace {
std::atomic<std::uint64_t> gWriteFaultBudget{kNoWriteFault};
} // namespace

void SetWriteFaultAfterBytes(std::uint64_t bytes) noexcept {
    gWriteFaultBudget.store(bytes, std::memory_order_relaxed);
}

std::uint64_t WriteFaultBudget() noexcept {
    return gWriteFaultBudget.load(std::memory_order_relaxed);
}

} // namespace internal

namespace {

constexpr std::array<char, 8> kMagic{'Q', 'C', 'X', 'T', 'S', 'B', '0', '1'};
constexpr std::uint32_t kFormatVersion = 1;
constexpr const char* kRunPrefix = "qcx-scratch-";
constexpr const char* kLockName = "owner.lock";

/// The 64-byte block-file header. Native byte order: a scratch file is read
/// back by the process that wrote it.
struct BlockFileHeader {
    std::array<char, 8> magic{}; ///< "QCXTSB01".
    std::uint32_t version = 0; ///< kFormatVersion.
    std::uint32_t rank = 0; ///< 1..4.
    std::uint64_t idHash = 0; ///< TensorId::Hash().
    std::uint64_t blockKey = 0; ///< The block's linear key.
    std::uint64_t elementCount = 0; ///< Payload doubles.
    std::uint64_t checksum = 0; ///< FNV-1a-64 over the payload bytes.
    std::array<std::uint32_t, 4> extents{}; ///< Block extents; unused entries 0.
};

static_assert(sizeof(BlockFileHeader) == ScratchDirectory::kHeaderBytes);

std::uint64_t Fnv1a64(std::span<const double> payload) noexcept {
    std::uint64_t hash = 0xcbf29ce484222325ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(payload.data());

    for (std::size_t i = 0; i < payload.size_bytes(); ++i)
    {
        hash ^= bytes[i];
        hash *= 0x100000001b3ull;
    }

    return hash;
}

std::string BlockFileName(const TensorId& id, std::uint64_t blockKey) {
    std::array<char, 24> key{};
    std::snprintf(key.data(), key.size(), "%016llx", static_cast<unsigned long long>(blockKey));
    return id.Text() + "." + key.data() + ".blk";
}

/// The run-lifetime OS lock on owner.lock. Released by the OS on any exit.
class OwnerLock {
public:
    OwnerLock() = default;
    OwnerLock(const OwnerLock&) = delete;
    OwnerLock& operator=(const OwnerLock&) = delete;
    OwnerLock(OwnerLock&&) = delete;
    OwnerLock& operator=(OwnerLock&&) = delete;

    static bool TryAcquire(const std::filesystem::path& path, OwnerLock& lock) {
#ifdef _WIN32
        HANDLE handle = CreateFileW(path.c_str(),
                                    GENERIC_READ | GENERIC_WRITE,
                                    0,
                                    nullptr,
                                    OPEN_ALWAYS,
                                    FILE_ATTRIBUTE_NORMAL,
                                    nullptr);

        if (handle == INVALID_HANDLE_VALUE)
        {
            return false;
        }

        lock._handle = handle;
        return true;
#else
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);

        if (fd < 0)
        {
            return false;
        }

        if (::flock(fd, LOCK_EX | LOCK_NB) != 0)
        {
            ::close(fd);
            return false;
        }

        lock._fd = fd;
        return true;
#endif
    }

    void Release() noexcept {
#ifdef _WIN32
        if (_handle != nullptr)
        {
            CloseHandle(static_cast<HANDLE>(_handle));
            _handle = nullptr;
        }
#else
        if (_fd >= 0)
        {
            ::close(_fd);
            _fd = -1;
        }
#endif
    }

    ~OwnerLock() {
        Release();
    }

private:
#ifdef _WIN32
    void* _handle = nullptr;
#else
    int _fd = -1;
#endif
};

std::uint64_t ProcessId() noexcept {
#ifdef _WIN32
    return static_cast<std::uint64_t>(_getpid());
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

std::uint64_t DirectoryBytes(const std::filesystem::path& directory) {
    std::uint64_t bytes = 0;
    std::error_code ec;

    for (const auto& entry : std::filesystem::directory_iterator(directory, ec))
    {
        if (entry.is_regular_file(ec))
        {
            bytes += entry.file_size(ec);
        }
    }

    return bytes;
}

} // namespace

struct ScratchDirectory::State {
    ScratchOptions options;
    std::filesystem::path path;
    OwnerLock lock;
    mutable std::mutex mutex;
    std::set<std::string> registered;
    std::uint64_t diskBytes = 0;
    std::uint64_t peakDiskBytes = 0;
    std::uint64_t fileCount = 0;
    bool closed = false;
};

ScratchDirectory::ScratchDirectory(std::unique_ptr<State> state) : _state(std::move(state)) {}

qcx::Result<SweepReport> ScratchDirectory::SweepStale(const std::filesystem::path& root) {
    SweepReport report;
    std::error_code ec;

    for (const auto& entry : std::filesystem::directory_iterator(root, ec))
    {
        const std::string name = entry.path().filename().string();

        if (!entry.is_directory(ec) || name.rfind(kRunPrefix, 0) != 0)
        {
            continue;
        }

        OwnerLock probe;

        // A missing owner.lock is stale by definition: Create makes the run
        // directory and takes the lock immediately, so a directory without one
        // belongs to an owner that died in between. TryAcquire creates the
        // file, so the probe itself settles the case (a live owner that has
        // not yet locked loses the race and its own Create fails cleanly).
        if (!OwnerLock::TryAcquire(entry.path() / kLockName, probe))
        {
            ++report.live;
            continue;
        }

        // The lock was free: its owner is gone. Release before removing, so
        // Windows can delete the lock file itself.
        probe.Release();
        report.bytesFreed += DirectoryBytes(entry.path());
        std::filesystem::remove_all(entry.path(), ec);
        ++report.removed;
    }

    return report;
}

qcx::Result<std::unique_ptr<ScratchDirectory>> ScratchDirectory::Create(
    const ScratchOptions& options) {
    std::error_code ec;
    std::filesystem::create_directories(options.root, ec);

    if (ec)
    {
        return std::unexpected(
            Refuse(refusal::kScratchDirectoryFailed, options.root.string() + ": " + ec.message()));
    }

    if (options.sweepStale)
    {
        // Best effort by contract: the sweep removes other runs' stale files
        // and a failure here must not stop this run from creating its root.
        // NOLINTNEXTLINE(bugprone-unused-return-value)
        (void)SweepStale(options.root);
    }

    auto state = std::make_unique<State>();
    state->options = options;
    const auto nonce =
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());

    for (std::uint64_t attempt = 0; attempt < 16; ++attempt)
    {
        const std::string name = std::string{kRunPrefix} + std::to_string(ProcessId()) + "-" +
                                 std::to_string(nonce + attempt);
        const auto candidate = options.root / name;

        if (std::filesystem::create_directory(candidate, ec))
        {
            state->path = candidate;
            break;
        }
    }

    if (state->path.empty() || !OwnerLock::TryAcquire(state->path / kLockName, state->lock))
    {
        return std::unexpected(Refuse(refusal::kScratchDirectoryFailed, options.root.string()));
    }

    return std::unique_ptr<ScratchDirectory>(new ScratchDirectory(std::move(state)));
}

const std::filesystem::path& ScratchDirectory::Path() const noexcept {
    return _state->path;
}

qcx::Result<void> ScratchDirectory::CheckSpace(std::uint64_t bytes) const {
    std::lock_guard guard(_state->mutex);
    const std::uint64_t quota = _state->options.quotaBytes;

    if (quota != 0 && bytes > quota - std::min(quota, _state->diskBytes))
    {
        return std::unexpected(
            Refuse(refusal::kScratchInsufficientSpace,
                   std::to_string(bytes) + " bytes needed, quota leaves " +
                       std::to_string(quota - std::min(quota, _state->diskBytes))));
    }

    std::error_code ec;
    const auto space = std::filesystem::space(_state->path, ec);

    if (ec || space.available < bytes + _state->options.reserveFreeBytes)
    {
        return std::unexpected(
            Refuse(refusal::kScratchInsufficientSpace,
                   std::to_string(bytes) + " bytes needed on " + _state->path.string()));
    }

    return {};
}

qcx::Result<void> ScratchDirectory::WriteBlockFile(const TensorId& id,
                                                   std::uint64_t blockKey,
                                                   std::span<const std::uint32_t> extents,
                                                   std::span<const double> payload) {
    BlockFileHeader header;
    header.magic = kMagic;
    header.version = kFormatVersion;
    header.rank = static_cast<std::uint32_t>(extents.size());
    header.idHash = id.Hash();
    header.blockKey = blockKey;
    header.elementCount = payload.size();
    header.checksum = Fnv1a64(payload);
    std::copy(extents.begin(), extents.end(), header.extents.begin());

    const auto finalPath = _state->path / BlockFileName(id, blockKey);
    auto tmpPath = finalPath;
    tmpPath += ".tmp";
    const std::uint64_t fileBytes = kHeaderBytes + payload.size_bytes();

    std::lock_guard guard(_state->mutex);
    std::error_code ec;
    const bool replacing = std::filesystem::exists(finalPath, ec);
    const std::uint64_t quota = _state->options.quotaBytes;
    const std::uint64_t afterWrite = _state->diskBytes + (replacing ? 0 : fileBytes);

    if (quota != 0 && afterWrite > quota)
    {
        return std::unexpected(Refuse(refusal::kScratchQuotaExceeded,
                                      std::to_string(afterWrite) + " > " + std::to_string(quota)));
    }

    std::FILE* file = std::fopen(tmpPath.string().c_str(), "wb");

    if (file == nullptr)
    {
        return std::unexpected(Refuse(refusal::kScratchWriteFailed, tmpPath.string()));
    }

    // Write the header and payload, letting the injected fault cut the write
    // where a full volume would.
    const auto writeBytes = [file](const void* data, std::size_t size) {
        const std::uint64_t budget = internal::WriteFaultBudget();

        if (budget != internal::kNoWriteFault && size > budget)
        {
            std::fwrite(data, 1, static_cast<std::size_t>(budget), file);
            internal::SetWriteFaultAfterBytes(0);
            return false;
        }

        if (budget != internal::kNoWriteFault)
        {
            internal::SetWriteFaultAfterBytes(budget - size);
        }

        return std::fwrite(data, 1, size, file) == size;
    };

    bool ok = writeBytes(&header, sizeof(header));
    ok = ok && writeBytes(payload.data(), payload.size_bytes());
    ok = (std::fflush(file) == 0) && ok;
    ok = (std::fclose(file) == 0) && ok;

    if (!ok)
    {
        std::filesystem::remove(tmpPath, ec);
        return std::unexpected(
            Refuse(refusal::kScratchWriteFailed,
                   finalPath.filename().string() + " (" + std::to_string(fileBytes) + " bytes)"));
    }

    std::filesystem::rename(tmpPath, finalPath, ec);

    if (ec)
    {
        std::filesystem::remove(tmpPath, ec);
        return std::unexpected(Refuse(refusal::kScratchWriteFailed, finalPath.string()));
    }

    if (!replacing)
    {
        _state->diskBytes += fileBytes;
        _state->peakDiskBytes = std::max(_state->peakDiskBytes, _state->diskBytes);
        ++_state->fileCount;
    }

    return {};
}

qcx::Result<void> ScratchDirectory::ReadBlockFile(const TensorId& id,
                                                  std::uint64_t blockKey,
                                                  std::span<const std::uint32_t> extents,
                                                  std::span<double> out) const {
    const auto path = _state->path / BlockFileName(id, blockKey);
    std::FILE* file = std::fopen(path.string().c_str(), "rb");

    if (file == nullptr)
    {
        return std::unexpected(
            Refuse(refusal::kBlockFileCorrupt, path.filename().string() + " is missing"));
    }

    BlockFileHeader header;
    bool ok = std::fread(&header, sizeof(header), 1, file) == 1;
    ok = ok && header.magic == kMagic && header.version == kFormatVersion &&
         header.rank == extents.size() && header.idHash == id.Hash() &&
         header.blockKey == blockKey && header.elementCount == out.size() &&
         std::equal(extents.begin(), extents.end(), header.extents.begin());
    ok = ok && std::fread(out.data(), sizeof(double), out.size(), file) == out.size();
    // A longer file than its header says is as wrong as a shorter one.
    ok = ok && std::fgetc(file) == EOF;
    std::fclose(file);

    if (!ok || Fnv1a64(out) != header.checksum)
    {
        return std::unexpected(Refuse(refusal::kBlockFileCorrupt, path.filename().string()));
    }

    return {};
}

// (blockKey, payloadBytes) are both counts and are not interchangeable: the
// key names the block, the payload size uncharges the quota. BEGIN/END
// because the diagnostic lands on a later parameter line of the multi-line
// definition.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void ScratchDirectory::RemoveBlockFile(const TensorId& id,
                                       std::uint64_t blockKey,
                                       std::uint64_t payloadBytes) noexcept {
    std::lock_guard guard(_state->mutex);
    std::error_code ec;

    if (std::filesystem::remove(_state->path / BlockFileName(id, blockKey), ec))
    {
        _state->diskBytes -= std::min(_state->diskBytes, kHeaderBytes + payloadBytes);
        --_state->fileCount;
    }
}

// NOLINTEND(bugprone-easily-swappable-parameters)

qcx::Result<void> ScratchDirectory::RegisterStore(const TensorId& id) {
    std::lock_guard guard(_state->mutex);

    if (!_state->registered.insert(id.Text()).second)
    {
        return std::unexpected(Refuse(refusal::kDuplicateTensorId, id.Text()));
    }

    return {};
}

void ScratchDirectory::UnregisterStore(const TensorId& id) noexcept {
    std::lock_guard guard(_state->mutex);
    _state->registered.erase(id.Text());
}

std::uint64_t ScratchDirectory::DiskBytes() const noexcept {
    std::lock_guard guard(_state->mutex);
    return _state->diskBytes;
}

std::uint64_t ScratchDirectory::PeakDiskBytes() const noexcept {
    std::lock_guard guard(_state->mutex);
    return _state->peakDiskBytes;
}

std::uint64_t ScratchDirectory::FileCount() const noexcept {
    std::lock_guard guard(_state->mutex);
    return _state->fileCount;
}

qcx::Result<void> ScratchDirectory::Close() {
    std::lock_guard guard(_state->mutex);

    if (_state->closed)
    {
        return {};
    }

    if (!_state->registered.empty())
    {
        return std::unexpected(Refuse(refusal::kStoresAlive, *_state->registered.begin()));
    }

    std::vector<std::string> leaked;
    std::error_code ec;

    for (const auto& entry : std::filesystem::directory_iterator(_state->path, ec))
    {
        if (entry.path().filename() != kLockName)
        {
            leaked.push_back(entry.path().filename().string());
        }
    }

    _state->closed = true;
    _state->lock.Release();

    if (!_state->options.keepOnExit)
    {
        std::filesystem::remove_all(_state->path, ec);
    }

    if (!leaked.empty())
    {
        std::sort(leaked.begin(), leaked.end());
        std::string detail = std::to_string(leaked.size()) + " file(s), first " + leaked.front();
        return std::unexpected(Refuse(refusal::kScratchLeak, detail));
    }

    return {};
}

ScratchDirectory::~ScratchDirectory() {
    if (_state != nullptr && !_state->closed)
    {
        _state->lock.Release();

        if (!_state->options.keepOnExit)
        {
            std::error_code ec;
            std::filesystem::remove_all(_state->path, ec);
        }
    }
}

} // namespace qcx::tensorstore
