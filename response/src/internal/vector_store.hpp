#pragma once

/// \file
/// Lists of equally long vectors that live in memory or in files.
///
/// The excitation solver keeps its trial vectors and their images here. It
/// reads and writes them in the same order in both cases, so a solve gives the
/// same bits with either storage.
///
/// FILES. A vector is one file: a 64-byte header (magic, format version, list,
/// index, element count, FNV-1a-64 checksum of the payload) and the elements in
/// native byte order. It is written under a temporary name and renamed, so its
/// final name never shows a partly written vector.
///
/// CHECKPOINTS. A checkpoint is one text file that names the lists, their
/// sizes and the caller's state, replaced by a rename as well. Files of a list
/// that the last checkpoint names are removed only after the next checkpoint
/// has replaced it, so there is always one complete state to continue from.
/// The files are not flushed to the medium: they survive the end of the
/// process, not a loss of power. A file damaged by one fails its checksum.

#include "qcx/error.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qcx::response::internal {

/// Counted traffic and extent of a store.
struct VectorStoreWork {
    std::uint64_t vectorsWritten = 0; ///< Vector files written.
    std::uint64_t vectorsRead = 0; ///< Vector files read.
    std::uint64_t bytesWritten = 0; ///< Payload bytes written.
    std::uint64_t bytesRead = 0; ///< Payload bytes read.
    std::uint64_t diskBytes = 0; ///< Bytes of the vector files now, headers included.
    std::uint64_t peakDiskBytes = 0; ///< The largest diskBytes.
    std::uint64_t memoryBytes = 0; ///< Bytes of vectors held in memory now.
    std::uint64_t peakMemoryBytes = 0; ///< The largest memoryBytes.
    std::size_t checkpoints = 0; ///< Checkpoints written.
};

/// The FNV-1a-64 hash of \p bytes, continued from \p seed.
std::uint64_t HashBytes(const void* data,
                        std::size_t bytes,
                        std::uint64_t seed = 14695981039346656037ULL);

class VectorStore;

/// A growing list of vectors. Lists are made by VectorStore::NewList and must
/// not outlive the store.
class VectorList {
public:
    VectorList() = default;
    VectorList(VectorList&& other) noexcept;
    VectorList& operator=(VectorList&& other) noexcept;
    VectorList(const VectorList&) = delete;
    VectorList& operator=(const VectorList&) = delete;
    ~VectorList();

    std::size_t Size() const {
        return _size;
    }

    /// Adds \p vector at the end.
    qcx::Result<void> Append(std::vector<double> vector);

    /// Vector \p index: the stored one, or \p buffer after it was filled from
    /// the file. The reference is valid until the list or the buffer changes.
    qcx::Result<const std::vector<double>*> Read(std::size_t index,
                                                 std::vector<double>& buffer) const;

private:
    friend class VectorStore;
    void Release() noexcept;
    VectorStore* _store = nullptr;
    std::uint64_t _id = 0;
    std::size_t _size = 0;
    std::vector<std::vector<double>> _vectors; // Empty when the store uses files.
};

/// Vectors in memory that belong to the solver's working set, counted by the
/// store. All large buffers of the solver are taken from here, so the peak
/// that the store reports is the peak of the solver.
class WorkVectors {
public:
    WorkVectors() = default;
    WorkVectors(VectorStore& store, std::size_t count);
    WorkVectors(WorkVectors&& other) noexcept;
    WorkVectors& operator=(WorkVectors&& other) noexcept;
    WorkVectors(const WorkVectors&) = delete;
    WorkVectors& operator=(const WorkVectors&) = delete;
    ~WorkVectors();

    std::vector<std::vector<double>>& Vectors() {
        return _vectors;
    }

    std::vector<double>& operator[](std::size_t index) {
        return _vectors[index];
    }

    std::size_t Size() const {
        return _vectors.size();
    }

    /// Vector \p index, handed over with its bytes.
    std::vector<double> Take(std::size_t index);

private:
    void Release() noexcept;
    VectorStore* _store = nullptr;
    std::uint64_t _bytes = 0;
    std::vector<std::vector<double>> _vectors;
};

/// What a checkpoint found on disk holds.
struct Checkpoint {
    std::string state; ///< The caller's text, as given to WriteCheckpoint.
    std::vector<VectorList> lists; ///< The lists, in the order they were given.
};

class VectorStore {
public:
    /// A store in memory.
    static std::unique_ptr<VectorStore> InMemory(std::size_t dimension);

    /// A store in the files of \p directory, which is created when missing.
    /// \param dimension Elements per vector.
    /// \param directory The directory; one solve at a time may use it.
    /// \param diskLimitBytes Largest total size of the files; 0 for no limit.
    /// \param resume Continue from the checkpoint in the directory if there is
    /// one. Without it a directory that holds a checkpoint is refused.
    /// \param identity Names the calculation; one line. A checkpoint made
    /// under another identity is refused.
    static qcx::Result<std::unique_ptr<VectorStore>> OnDisk(std::size_t dimension,
                                                            const std::filesystem::path& directory,
                                                            std::uint64_t diskLimitBytes,
                                                            bool resume,
                                                            std::string identity);

    ~VectorStore();
    VectorStore(const VectorStore&) = delete;
    VectorStore& operator=(const VectorStore&) = delete;

    std::size_t Dimension() const {
        return _dimension;
    }

    bool UsesFiles() const {
        return !_directory.empty();
    }

    VectorList NewList();

    /// The checkpoint found by OnDisk, once; empty when there was none.
    std::optional<Checkpoint> TakeCheckpoint();

    /// Makes \p state and the present content of \p lists the state a later
    /// solve continues from. Does nothing in memory.
    qcx::Result<void> WriteCheckpoint(std::string_view state,
                                      const std::vector<const VectorList*>& lists);

    /// Removes the checkpoint and every file of the store: the solve is done.
    void RemoveCheckpoint();

    const VectorStoreWork& Work() const {
        return _work;
    }

private:
    friend class VectorList;
    friend class WorkVectors;
    explicit VectorStore(std::size_t dimension);
    std::filesystem::path FileOf(std::uint64_t list, std::size_t index) const;
    qcx::Result<void> WriteVector(std::uint64_t list,
                                  std::size_t index,
                                  const std::vector<double>& vector);
    qcx::Result<void> ReadVector(std::uint64_t list, std::size_t index, std::vector<double>& out);
    void RemoveVectors(std::uint64_t list, std::size_t size);
    qcx::Result<void> LoadCheckpoint();
    void HoldMemory(std::uint64_t bytes);

    struct NamedList {
        std::uint64_t id = 0;
        std::size_t size = 0;
    };

    std::size_t _dimension = 0;
    std::filesystem::path _directory; // Empty: memory.
    bool _madeDirectory = false;
    std::uint64_t _diskLimit = 0;
    std::string _identity;
    std::uint64_t _nextId = 0;
    std::vector<NamedList> _named; // The lists of the checkpoint on disk.
    std::vector<NamedList> _retired; // Dropped since then, still on disk.
    std::optional<Checkpoint> _found;
    VectorStoreWork _work;
};

} // namespace qcx::response::internal
