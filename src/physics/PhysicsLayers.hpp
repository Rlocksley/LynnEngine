#pragma once

#include "Global.hpp"
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Body/Body.h>
#include <Jolt/Physics/Body/BodyFilter.h>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace Lynn {

    namespace BroadPhaseLayers {
        static constexpr ::JPH::BroadPhaseLayer NON_MOVING(0);
        static constexpr ::JPH::BroadPhaseLayer MOVING(1);
        static constexpr ::JPH::BroadPhaseLayer SENSOR(2);
        static constexpr ::JPH::uint NUM_BROAD_PHASE_LAYERS = 3;
    }

    enum class BroadPhaseKind : uint8_t {
        NonMoving = 0,
        Moving    = 1,
        Sensor    = 2,
    };

    // Lightweight typed handle representing a game-defined Jolt ObjectLayer (0..63).
    struct PhysicsLayer {
        static constexpr ::JPH::ObjectLayer kInvalid = 0xFFFF;

        ::JPH::ObjectLayer id{kInvalid};

        constexpr PhysicsLayer() = default;
        constexpr PhysicsLayer(::JPH::ObjectLayer value) : id(value) {}

        constexpr operator ::JPH::ObjectLayer() const { return id; }
        constexpr bool isValid() const { return id != kInvalid; }
        constexpr uint64_t bit() const { return (id < 64u) ? (1ull << id) : 0ull; }

        constexpr bool operator==(const PhysicsLayer& rhs) const = default;
    };

    // 64-bit collision / spatial-query filter mask built from game-defined PhysicsLayer handles.
    struct PhysicsLayerMask {
        uint64_t bits{~0ull};

        static constexpr PhysicsLayerMask all()  { return {~0ull}; }
        static constexpr PhysicsLayerMask none() { return {0ull}; }

        template <typename... LayerT>
        static constexpr PhysicsLayerMask of(LayerT... layers) {
            uint64_t m = 0ull;
            ((m |= PhysicsLayer(layers).bit()), ...);
            return {m};
        }

        constexpr bool contains(PhysicsLayer layer) const {
            return layer.isValid() && ((bits & layer.bit()) != 0ull);
        }

        constexpr PhysicsLayerMask operator|(PhysicsLayerMask rhs) const { return {bits | rhs.bits}; }
        constexpr PhysicsLayerMask operator&(PhysicsLayerMask rhs) const { return {bits & rhs.bits}; }
        constexpr PhysicsLayerMask operator~() const { return {~bits}; }
        constexpr bool operator==(const PhysicsLayerMask& rhs) const = default;
    };

    namespace Component {

        // World-scoped registry where game modules define custom hit layers and collision rules
        // before PhysicsCore lazily finalizes JPH::PhysicsSystem on the first PhysicsInit tick.
        struct PhysicsLayerRegistry {
            static constexpr uint32_t kMaxLayers = 64u;

            PhysicsLayer define(std::string name, BroadPhaseKind broadPhase) {
                LYNN_ASSERT(!finalized_, "PhysicsLayerRegistry", "define",
                    "Cannot define new physics layers after PhysicsSystem has been initialized.");
                LYNN_ASSERT(entries_.size() < kMaxLayers, "PhysicsLayerRegistry", "define",
                    "Exceeded maximum number of physics layers (64).");

                const ::JPH::ObjectLayer id = static_cast<::JPH::ObjectLayer>(entries_.size());
                entries_.push_back({std::move(name), broadPhase});
                matrix_.push_back(0ull);
                objectVsBroadPhase_.push_back(0u);

                if (!defaultStatic_.isValid()  && broadPhase == BroadPhaseKind::NonMoving) defaultStatic_  = PhysicsLayer{id};
                if (!defaultDynamic_.isValid() && broadPhase == BroadPhaseKind::Moving)    defaultDynamic_ = PhysicsLayer{id};
                if (!defaultSensor_.isValid()  && broadPhase == BroadPhaseKind::Sensor)    defaultSensor_  = PhysicsLayer{id};

                return PhysicsLayer{id};
            }

            void allow(PhysicsLayer a, PhysicsLayer b) {
                LYNN_ASSERT(!finalized_, "PhysicsLayerRegistry", "allow",
                    "Cannot modify collision matrix after PhysicsSystem has been initialized.");
                if (!a.isValid() || !b.isValid()) return;
                if (a.id >= matrix_.size() || b.id >= matrix_.size()) return;
                matrix_[a.id] |= (1ull << b.id);
                matrix_[b.id] |= (1ull << a.id);
            }

            void disallow(PhysicsLayer a, PhysicsLayer b) {
                LYNN_ASSERT(!finalized_, "PhysicsLayerRegistry", "disallow",
                    "Cannot modify collision matrix after PhysicsSystem has been initialized.");
                if (!a.isValid() || !b.isValid()) return;
                if (a.id >= matrix_.size() || b.id >= matrix_.size()) return;
                matrix_[a.id] &= ~(1ull << b.id);
                matrix_[b.id] &= ~(1ull << a.id);
            }

            void setDefaultStaticLayer(PhysicsLayer l)  { defaultStatic_ = l; }
            void setDefaultDynamicLayer(PhysicsLayer l) { defaultDynamic_ = l; }
            void setDefaultSensorLayer(PhysicsLayer l)  { defaultSensor_ = l; }

            PhysicsLayer defaultStaticLayer() const  { return defaultStatic_.isValid()  ? defaultStatic_  : PhysicsLayer{0}; }
            PhysicsLayer defaultDynamicLayer() const { return defaultDynamic_.isValid() ? defaultDynamic_ : PhysicsLayer{0}; }
            PhysicsLayer defaultSensorLayer() const  { return defaultSensor_.isValid()  ? defaultSensor_  : defaultDynamicLayer(); }

            PhysicsLayer find(std::string_view name) const {
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (entries_[i].name == name) return PhysicsLayer{static_cast<::JPH::ObjectLayer>(i)};
                }
                return PhysicsLayer{};
            }

            bool     empty() const       { return entries_.empty(); }
            bool     isFinalized() const { return finalized_; }
            uint32_t layerCount() const  { return static_cast<uint32_t>(entries_.size()); }

            // Fallback general 3-layer preset used only if a game defined zero custom layers.
            void registerDefaultLayers() {
                if (!entries_.empty() || finalized_) return;
                const auto s = define("DefaultStatic",  BroadPhaseKind::NonMoving);
                const auto d = define("DefaultDynamic", BroadPhaseKind::Moving);
                const auto t = define("DefaultSensor",  BroadPhaseKind::Sensor);
                allow(s, d);
                allow(d, d);
                allow(d, t);
                allow(s, t);
                defaultStatic_  = s;
                defaultDynamic_ = d;
                defaultSensor_  = t;
            }

            void finalize() {
                if (finalized_) return;
                if (entries_.empty()) {
                    registerDefaultLayers();
                }
                const size_t n = entries_.size();
                objectVsBroadPhase_.assign(n, 0u);
                for (size_t a = 0; a < n; ++a) {
                    uint8_t bpMask = 0u;
                    const uint64_t row = matrix_[a];
                    for (size_t b = 0; b < n; ++b) {
                        if ((row >> b) & 1ull) {
                            bpMask |= static_cast<uint8_t>(1u << static_cast<uint8_t>(entries_[b].broadPhase));
                        }
                    }
                    objectVsBroadPhase_[a] = bpMask;
                }
                finalized_ = true;
            }

            bool shouldCollide(::JPH::ObjectLayer a, ::JPH::ObjectLayer b) const {
                if (a >= matrix_.size() || b >= matrix_.size()) return false;
                return ((matrix_[a] >> b) & 1ull) != 0ull;
            }

            bool shouldCollideBroadPhase(::JPH::ObjectLayer a, ::JPH::BroadPhaseLayer bp) const {
                if (a >= objectVsBroadPhase_.size()) return false;
                const auto bpIdx = static_cast<::JPH::BroadPhaseLayer::Type>(bp);
                if (bpIdx >= BroadPhaseLayers::NUM_BROAD_PHASE_LAYERS) return false;
                return ((objectVsBroadPhase_[a] >> bpIdx) & 1u) != 0u;
            }

            ::JPH::BroadPhaseLayer getBroadPhaseLayer(::JPH::ObjectLayer a) const {
                if (a >= entries_.size()) return BroadPhaseLayers::MOVING;
                return ::JPH::BroadPhaseLayer(static_cast<::JPH::BroadPhaseLayer::Type>(entries_[a].broadPhase));
            }

            const char* getLayerName(::JPH::ObjectLayer a) const {
                if (a >= entries_.size()) return "INVALID";
                return entries_[a].name.c_str();
            }

        private:
            struct Entry {
                std::string    name;
                BroadPhaseKind broadPhase{BroadPhaseKind::Moving};
            };

            std::vector<Entry>    entries_;
            std::vector<uint64_t> matrix_;
            std::vector<uint8_t>  objectVsBroadPhase_;
            PhysicsLayer          defaultStatic_{};
            PhysicsLayer          defaultDynamic_{};
            PhysicsLayer          defaultSensor_{};
            bool                  finalized_{false};
        };

    } // namespace Component

    namespace Physics {

        // Jolt broadphase & object-layer filter adapters backed by an immutable finalized snapshot
        // of Component::PhysicsLayerRegistry (zero worker-thread lock contention!).
        class RegistryBroadPhaseLayerInterface final : public ::JPH::BroadPhaseLayerInterface {
        public:
            explicit RegistryBroadPhaseLayerInterface(Component::PhysicsLayerRegistry snapshot)
                : registry_(std::move(snapshot)) {}

            ::JPH::uint GetNumBroadPhaseLayers() const override {
                return BroadPhaseLayers::NUM_BROAD_PHASE_LAYERS;
            }

            ::JPH::BroadPhaseLayer GetBroadPhaseLayer(::JPH::ObjectLayer layer) const override {
                return registry_.getBroadPhaseLayer(layer);
            }

#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
            const char* GetBroadPhaseLayerName(::JPH::BroadPhaseLayer layer) const override {
                switch (static_cast<::JPH::BroadPhaseLayer::Type>(layer)) {
                    case 0:  return "NON_MOVING";
                    case 1:  return "MOVING";
                    case 2:  return "SENSOR";
                    default: return "UNKNOWN";
                }
            }
#endif
        private:
            Component::PhysicsLayerRegistry registry_;
        };

        class RegistryObjectVsBroadPhaseFilter final : public ::JPH::ObjectVsBroadPhaseLayerFilter {
        public:
            explicit RegistryObjectVsBroadPhaseFilter(Component::PhysicsLayerRegistry snapshot)
                : registry_(std::move(snapshot)) {}

            bool ShouldCollide(::JPH::ObjectLayer a, ::JPH::BroadPhaseLayer bp) const override {
                return registry_.shouldCollideBroadPhase(a, bp);
            }
        private:
            Component::PhysicsLayerRegistry registry_;
        };

        class RegistryObjectLayerPairFilter final : public ::JPH::ObjectLayerPairFilter {
        public:
            explicit RegistryObjectLayerPairFilter(Component::PhysicsLayerRegistry snapshot)
                : registry_(std::move(snapshot)) {}

            bool ShouldCollide(::JPH::ObjectLayer a, ::JPH::ObjectLayer b) const override {
                return registry_.shouldCollide(a, b);
            }
        private:
            Component::PhysicsLayerRegistry registry_;
        };

        // Spatial query object-layer filter using PhysicsLayerMask
        class LayerMaskObjectFilter final : public ::JPH::ObjectLayerFilter {
        public:
            explicit LayerMaskObjectFilter(PhysicsLayerMask mask) : mask_(mask) {}
            bool ShouldCollide(::JPH::ObjectLayer layer) const override {
                return mask_.contains(PhysicsLayer{layer});
            }
        private:
            PhysicsLayerMask mask_;
        };

        // Spatial query body filter (ignores entity + optional sensors)
        class QueryBodyFilter final : public ::JPH::BodyFilter {
        public:
            QueryBodyFilter(uint64_t ignoreUserData, bool ignoreSensors)
                : ignoreUserData_(ignoreUserData), ignoreSensors_(ignoreSensors) {}

            bool ShouldCollideLocked(const ::JPH::Body& body) const override {
                if (ignoreUserData_ != 0u && body.GetUserData() == ignoreUserData_) return false;
                if (ignoreSensors_ && body.IsSensor()) return false;
                return true;
            }
        private:
            uint64_t ignoreUserData_{0u};
            bool     ignoreSensors_{false};
        };

    } // namespace Physics

} // namespace Lynn
