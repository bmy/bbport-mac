// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Vulkan::Motion {

struct VertexRange {
    uint32_t first{}, count{};
    bool operator==(const VertexRange&) const = default;
};

// Reserve only the vertices referenced by this draw, not the whole shared vertex buffer.
// Primitive restart markers are not vertex shader invocations. Reject signed overflow.
template <class Index, size_t Extent>
VertexRange IndexedRange(std::span<const Index, Extent> indices, int32_t base_vertex, bool restart) {
    uint32_t lo = UINT32_MAX, hi = 0;
    for (const auto index : indices) {
        if (restart && index == std::numeric_limits<Index>::max()) {
            continue;
        }
        lo = std::min(lo, uint32_t(index));
        hi = std::max(hi, uint32_t(index));
    }
    if (lo > hi || int64_t(lo) + base_vertex < 0 ||
        int64_t(hi) + base_vertex > INT32_MAX) {
        return {};
    }
    return {uint32_t(int64_t(lo) + base_vertex), hi - lo + 1};
}

// Vertex shader constant buffers (stride 16) of Bloodborne's G-buffer shaders: the 864-byte
// scene constants (camera), 416-byte model constants and palettes of 3x4 bone matrices
// (48 bytes per bone). Characters have 656+ bytes; weapons and props 2-8 bones (96-384).
// bbport: palettes of 16-64 KiB in whole bones (24576, 49152: 512-1024 bones, seen in Central
// Yharnam where the large beasts smeared under FSR) are LargeSkeleton: gated like small ones
// (history only while the palette changes), since instance data of static props may look the
// same. BB_MOTION_LARGE=0 leaves them to camera vectors as before (the default off macOS;
// BB_MOTION_LARGE=1 there).
enum class BufferRole { Other, Skeleton, SmallSkeleton, LargeSkeleton };
inline bool LargePalettesEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("BB_MOTION_LARGE");
        if (env && *env) {
            return env[0] != '0';
        }
#ifdef __APPLE__
        return true;
#else
        return false;
#endif
    }();
    return enabled;
}
inline BufferRole ClassifyBuffer(uint32_t size) {
    if (size > 16384 && size <= 65536 && size % 48 == 0 && LargePalettesEnabled()) {
        return BufferRole::LargeSkeleton;
    }
    if (size == 864 || size > 16384) {
        return BufferRole::Other;
    }
    if (size >= 640) {
        return BufferRole::Skeleton;
    }
    return size >= 96 && size % 48 == 0 ? BufferRole::SmallSkeleton : BufferRole::Other;
}

// Scanning and hashing the index list of every stored draw each frame took ~10% of the GPU
// thread. Static meshes keep their index buffers, so a result is reused and fully verified
// again every `Revalidate` frames. A stale result only costs camera-quality vectors: the
// shader bounds every history access by the stored range.
class IndexRangeCache {
public:
    static constexpr uint64_t Revalidate = 32, Unused = 600;
    struct Key {
        uint64_t address{};
        uint32_t count{}, index_size{};
        int32_t base_vertex{};
        bool restart{};
        bool operator==(const Key&) const = default;
    };
    struct Result {
        VertexRange range;
        uint64_t topology{};
    };
    struct Stats {
        uint64_t hits{}, scans{}, stale{};
    } stats;

    template <class Scan>
    Result Get(const Key& key, uint64_t frame, Scan&& scan) {
        auto& entry = entries[key];
        entry.last_use = frame;
        if (entry.valid && frame - entry.verified < Revalidate) {
            ++stats.hits;
            return entry.result;
        }
        ++stats.scans;
        const Result fresh = scan();
        if (entry.valid && (fresh.topology != entry.result.topology ||
                            !(fresh.range == entry.result.range))) {
            ++stats.stale; // the cached result was wrong for up to Revalidate frames
        }
        entry.result = fresh;
        entry.verified = frame;
        entry.valid = true;
        return entry.result;
    }
    void Trim(uint64_t frame) {
        std::erase_if(entries, [frame](const auto& e) { return frame - e.second.last_use > Unused; });
    }
    size_t Size() const { return entries.size(); }

private:
    struct Entry {
        Result result;
        uint64_t verified{}, last_use{};
        bool valid{};
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            uint64_t h = k.address * 0x9e3779b97f4a7c15ULL;
            h ^= (uint64_t(k.count) << 32 | uint32_t(k.base_vertex)) + (h << 6) + (h >> 2);
            h ^= uint64_t(k.index_size << 1 | uint32_t(k.restart)) + (h << 6) + (h >> 2);
            return size_t(h);
        }
    };
    std::unordered_map<Key, Entry, KeyHash> entries;
};

// Open-addressing map for the per-frame tables of History: entries are keyed per draw and
// the tables are cleared every frame. std::unordered_map allocated a node per insert (four
// per draw) and freed them all at the frame end; here clear() only starts a new generation.
template <class Key, class Value, class Hash>
class FlatMap {
public:
    FlatMap() : slots(64) {}

    Value& operator[](const Key& key) {
        return Insert(key).first->value;
    }
    /// Inserts `value` when `key` is absent (like std::unordered_map::emplace).
    void emplace(const Key& key, const Value& value) {
        const auto [slot, inserted] = Insert(key);
        if (inserted) {
            slot->value = value;
        }
    }
    const Value* find(const Key& key) const {
        const size_t mask = slots.size() - 1;
        for (size_t i = Start(key) & mask;; i = (i + 1) & mask) {
            const Slot& slot = slots[i];
            if (slot.generation != generation) {
                return nullptr;
            }
            if (slot.key == key) {
                return &slot.value;
            }
        }
    }
    void clear() {
        size = 0;
        if (++generation == 0) { // wrapped: stale slots could look current
            for (auto& slot : slots) {
                slot.generation = 0;
            }
            generation = 1;
        }
    }
    void swap(FlatMap& other) noexcept {
        slots.swap(other.slots);
        std::swap(size, other.size);
        std::swap(generation, other.generation);
    }

private:
    struct Slot {
        Key key{};
        Value value{};
        uint32_t generation = 0;
    };
    static size_t Start(const Key& key) {
        const uint64_t h = uint64_t(Hash{}(key)) * 0x9e3779b97f4a7c15ULL;
        return size_t(h ^ (h >> 29));
    }
    std::pair<Slot*, bool> Insert(const Key& key) {
        if ((size + 1) * 2 > slots.size()) {
            Grow();
        }
        const size_t mask = slots.size() - 1;
        for (size_t i = Start(key) & mask;; i = (i + 1) & mask) {
            Slot& slot = slots[i];
            if (slot.generation != generation) {
                slot = {key, Value{}, generation};
                ++size;
                return {&slot, true};
            }
            if (slot.key == key) {
                return {&slot, false};
            }
        }
    }
    void Grow() {
        std::vector<Slot> old(slots.size() * 2);
        old.swap(slots);
        const uint32_t live = generation;
        generation = 1;
        size = 0;
        for (const auto& slot : old) {
            if (slot.generation == live) {
                *Insert(slot.key).first = {slot.key, slot.value, generation};
            }
        }
    }

    std::vector<Slot> slots;
    size_t size = 0;
    uint32_t generation = 1;
};

inline uint32_t JitterPhases(uint32_t render_width, uint32_t output_width) {
    if (!render_width || !output_width) {
        return 8;
    }
    const double ratio = double(output_width) / render_width;
    return uint32_t(std::clamp(std::ceil(8.0 * ratio * ratio), 8.0, 256.0));
}

/// Texture LOD bias of the scene's materials under a temporal upscaler: log2(render / output) +
/// `offset`, never positive. AMD's FSR 3.1 / FSR 4 guides ("Mipmap biasing") give
/// log2(render / output) - 1, Native AA included (its jittered samples accumulate to more than
/// one per output pixel): Quality -1.58, Balanced -1.77, Performance -2, Native AA -1.
/// Based on CharlExMachina/pera-bloodborne@e40711cd by Carlos Eduardo Pérez Villanueva
/// (GPL-2.0-or-later).
inline float UpscalerMipBias(uint32_t render_width, uint32_t output_width, float offset) {
    if (!render_width || !output_width) {
        return 0.0f;
    }
    return std::min(0.0f, float(std::log2(double(render_width) / output_width)) + offset);
}

/// How far the camera went from one frame to the next. Cameras are view-to-world 3x4 rows (the
/// axes in columns 0-2, the position in column 3): `moved` in view units, `turned` the angle
/// between the view axes in degrees. Based on CharlExMachina/pera-bloodborne@b5d7ae51 by
/// Carlos Eduardo Pérez Villanueva (GPL-2.0-or-later).
struct CameraStep {
    float moved, turned;
};
inline CameraStep MeasureCameraStep(std::span<const float, 12> previous,
                                    std::span<const float, 12> current) {
    const double dx = current[3] - previous[3], dy = current[7] - previous[7],
                 dz = current[11] - previous[11];
    const double ax = previous[2], ay = previous[6], az = previous[10];
    const double bx = current[2], by = current[6], bz = current[10];
    const double lengths = std::sqrt((ax * ax + ay * ay + az * az) * (bx * bx + by * by + bz * bz));
    const double cosine = lengths > 0.0 ? (ax * bx + ay * by + az * bz) / lengths : -1.0;
    return {float(std::sqrt(dx * dx + dy * dy + dz * dz)),
            float(std::acos(std::clamp(cosine, -1.0, 1.0)) * 180.0 / 3.14159265358979323846)};
}
/// A camera cut (FSR guides, "Camera jump cuts": the upscaler's history is reset on the first
/// frame after one): the camera moved more than `distance` or turned more than `degrees` in one
/// frame. Non-finite cameras count as a cut.
inline bool IsCameraCut(CameraStep step, float distance, float degrees) {
    return !(step.moved <= distance && step.turned <= degrees);
}

// Instanced draws (the game's foliage: up to 64 bushes or flowers per draw) also carry a hash of
// their per-instance matrices: culling changes which objects the instances are as the camera
// turns, often at the same instance count, and instance i then read another bush's positions
// (frame generation drew bushes where there are none, 2026-10-20).
struct Draw {
    uint64_t shader{}, geometry{}, indices{}, topology{}, instance_data{};
    uint32_t index_count{}, instances{}, first_instance{};
    VertexRange vertices;
    bool operator==(const Draw& rhs) const = default;
};

// Where a draw's object is (its first bone's translation, world space). Repeated draws of one
// mesh are matched by their order (bbport, macOS: by the nearest anchor, NearestMatching); a
// match whose object jumped further than MaxStep since last frame is another object (an earlier
// one was culled) and gets camera vectors instead.
struct Anchor {
    float x{}, y{}, z{};
    bool valid{};
    static constexpr float MaxStep = 0.5f;
    bool Near(const Anchor& other) const {
        return Distance2(other) <= MaxStep * MaxStep;
    }
    /// bbport: squared distance; 0 when either is unknown (as Near: no evidence of another object).
    float Distance2(const Anchor& other) const {
        if (!valid || !other.valid) {
            return 0.0f;
        }
        const float dx = x - other.x, dy = y - other.y, dz = z - other.z;
        return dx * dx + dy * dy + dz * dz;
    }
    // Based on SrShadowy/bloodborne_pc@a5bdf0c by SrShadowy: a palette that stays the same while
    // the object itself moves (a rider, a carried corpse) was treated as camera motion.
    bool Moved(const Anchor& other) const {
        if (!valid || !other.valid) {
            return false;
        }
        const float dx = x - other.x, dy = y - other.y, dz = z - other.z;
        const float dist2 = dx * dx + dy * dy + dz * dz;
        return dist2 > 1e-6f && dist2 <= MaxStep * MaxStep;
    }
};

/// bbport: how repeated draws of one mesh (one identity, several objects: three enemies of a
/// kind, the messengers) find last frame's: the nearest unclaimed anchor among last frame's
/// draws of that identity (default on macOS), or their order (BB_MOTION_MATCH=order, upstream's
/// way and the default elsewhere). The game sorts its draws; when two such objects swapped
/// places in the list, both lost their history for that frame (a trail behind each).
inline bool NearestMatching() {
    static const bool nearest = [] {
        if (const char* env = std::getenv("BB_MOTION_MATCH"); env && *env) {
            return std::strcmp(env, "order") != 0;
        }
#ifdef __APPLE__
        return true;
#else
        return false;
#endif
    }();
    return nearest;
}

// CPU bookkeeping shared with the regression test. Draw identity includes topology and
// offsets: a reused index buffer or another submesh must never read uninitialised history.
class History {
public:
    explicit History(uint32_t capacity) : capacity{capacity} {}

    /// bbport: NearestMatching(); a member so the regression test can take either.
    bool nearest = NearestMatching();

    struct Allocation {
        uint32_t store{}, load{}, vertices{}, instances{}, first_vertex{}, first_instance{};
    };
    struct Stats {
        uint64_t draws{}, stored{}, loaded{}, unmatched{}, exhausted{}, invalid{}, still{}, jumped{};
    } stats;

    // A small skeleton (weapon, prop; most are static world pieces) only needs history
    // while its bone palette changes: with last frame's bones its motion is the camera's.
    // Checked before the index scan of Prepare, with a cheap identity. The first frame
    // of a change stores positions (nothing to load yet), the next one loads them.
    struct GateKey {
        uint64_t shader{}, geometry{}, indices{};
        uint32_t index_count{}, instances{}, first_instance{}, occurrence{};
        bool operator==(const GateKey&) const = default;
    };
    bool Moving(GateKey key, uint64_t palette, Anchor anchor = {}) {
        key.occurrence = 0;
        const GateKey base = key;
        key.occurrence = gate_occurrences[base]++;
        bool candidate = false;
        // Previous() only returns a near match (a jump is another object, as in Prepare).
        const auto* prev = Previous(gate_previous, gate_previous_occurrences, gate_claimed, base,
                                    key.occurrence, anchor, candidate);
        // a5bdf0c: bone palette or object position.
        const bool moving = prev && (prev->palette != palette || prev->anchor.Moved(anchor));
        gate_current.emplace(key, {palette, anchor});
        stats.still += moving ? 0 : 1;
        return moving;
    }

    void NextFrame() {
        previous.swap(current);
        current.clear();
        previous_occurrences.swap(occurrences);
        occurrences.clear();
        claimed.clear();
        gate_previous.swap(gate_current);
        gate_current.clear();
        gate_previous_occurrences.swap(gate_occurrences);
        gate_occurrences.clear();
        gate_claimed.clear();
        ++frame;
        used = 0;
    }

    Allocation Prepare(const Draw& draw, Anchor anchor = {}) {
        ++stats.draws;
        const Key base{draw, 0};
        Key key = base;
        key.occurrence = occurrences[base]++;
        const uint64_t count = uint64_t(draw.vertices.count) * draw.instances;
        if (!count || uint64_t(draw.vertices.first) + draw.vertices.count - 1 > INT32_MAX ||
            uint64_t(draw.first_instance) + draw.instances > UINT32_MAX) {
            ++stats.invalid;
            return {};
        }
        bool candidate = false;
        const auto* prev =
            Previous(previous, previous_occurrences, claimed, base, key.occurrence, anchor, candidate);
        Allocation result{0, 0, draw.vertices.count, draw.instances,
                          draw.vertices.first, draw.first_instance};
        if (candidate && !prev) {
            ++stats.jumped;
        }
        if (prev) {
            result.load = prev->store;
            ++stats.loaded;
        } else {
            ++stats.unmatched;
        }
        if (count <= capacity - used) {
            result.store = 1 + uint32_t(frame & 1) * capacity + used;
            used += uint32_t(count);
            current.emplace(key, {result.store, anchor});
            ++stats.stored;
        } else {
            ++stats.exhausted;
        }
        return result;
    }

    uint32_t Used() const { return used; }

private:
    /// Last frame's entry for this frame's `occurrence` of `base` (an identity): by order; or
    /// (nearest) by order when that one is unclaimed and near, else the unclaimed one of that
    /// identity nearest the anchor, within MaxStep. `candidate`: last frame had one to consider
    /// (none near enough: a jump).
    template <class K, class V, class H>
    const V* Previous(const FlatMap<K, V, H>& before, const FlatMap<K, uint32_t, H>& counts,
                      FlatMap<K, uint32_t, H>& taken, K base, uint32_t occurrence,
                      const Anchor& anchor, bool& candidate) const {
        if (!nearest) {
            K key = base;
            key.occurrence = occurrence;
            const V* prev = before.find(key);
            candidate = prev != nullptr;
            return prev && prev->anchor.Near(anchor) ? prev : nullptr;
        }
        {   // the order match first, when unclaimed and near (ties, close objects: as upstream)
            K key = base;
            key.occurrence = occurrence;
            const V* prev = taken.find(key) ? nullptr : before.find(key);
            if (prev && prev->anchor.Near(anchor)) {
                candidate = true;
                taken[key] = 1;
                return prev;
            }
            if (!anchor.valid) {
                candidate = prev != nullptr;
                return nullptr;
            }
        }
        const uint32_t* count = counts.find(base);
        candidate = false;
        if (!count) {
            return nullptr;
        }
        // Reorders are local (the game sorts by distance): the occurrences around this one.
        constexpr uint32_t Window = 16;
        const uint32_t first = occurrence > Window ? occurrence - Window : 0;
        const uint32_t end = std::min(*count, occurrence + Window + 1);
        const V* best = nullptr;
        K best_key = base;
        float best_distance = Anchor::MaxStep * Anchor::MaxStep;
        for (uint32_t k = first; k < end; ++k) {
            K key = base;
            key.occurrence = k;
            if (taken.find(key)) {
                continue;
            }
            const V* prev = before.find(key);
            if (!prev) {
                continue;
            }
            candidate = true;
            // An unknown anchor only when nothing known is near.
            const float distance = prev->anchor.valid ? prev->anchor.Distance2(anchor)
                                                      : Anchor::MaxStep * Anchor::MaxStep;
            if (distance < best_distance || (!best && distance <= best_distance)) {
                best = prev;
                best_key = key;
                best_distance = distance;
            }
        }
        if (best) {
            taken[best_key] = 1;
        }
        return best;
    }

    struct Key {
        Draw draw;
        uint32_t occurrence;
        bool operator==(const Key&) const = default;
    };
    struct Hash {
        size_t operator()(const Key& key) const {
            uint64_t h = 0;
            const auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
            const auto& d = key.draw;
            mix(d.shader); mix(d.geometry); mix(d.indices); mix(d.topology); mix(d.instance_data);
            mix(d.index_count); mix(d.instances); mix(d.first_instance);
            mix(d.vertices.first); mix(d.vertices.count); mix(key.occurrence);
            return size_t(h);
        }
    };
    uint32_t capacity{}, used{};
    uint64_t frame{};
    struct Stored {
        uint32_t store{};
        Anchor anchor;
    };
    FlatMap<Key, Stored, Hash> previous, current;
    FlatMap<Key, uint32_t, Hash> occurrences, previous_occurrences, claimed;
    struct GateHash {
        size_t operator()(const GateKey& key) const {
            uint64_t h = 0;
            const auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
            mix(key.shader); mix(key.geometry); mix(key.indices); mix(key.index_count);
            mix(key.instances); mix(key.first_instance); mix(key.occurrence);
            return size_t(h);
        }
    };
    struct Gate {
        uint64_t palette{};
        Anchor anchor;
    };
    FlatMap<GateKey, Gate, GateHash> gate_previous, gate_current;
    FlatMap<GateKey, uint32_t, GateHash> gate_occurrences, gate_previous_occurrences, gate_claimed;
};

} // namespace Vulkan::Motion
