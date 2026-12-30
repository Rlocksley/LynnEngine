#pragma once

// Tier 1: Core Canvas, Noise, Patterns & Substance-Grade Ops
#include "ProcTexTypes.hpp"
#include "ProcTexNoise.hpp"
#include "ProcTexPatterns.hpp"
#include "ProcTexOps.hpp"

// Tier 2: Composable MaterialBuilder Layer Stack, Cache & ECS Bridge
#include "ProcTexBuilder.hpp"
#include "ProcTexCache.hpp"
#include "ProcTexBridge.hpp"

// Tier 3: 8 Modular Domain Libraries + Optional Character Module
#include "domains/ProcTexTerrain.hpp"
#include "domains/ProcTexBotanical.hpp"
#include "domains/ProcTexGeology.hpp"
#include "domains/ProcTexSky.hpp"
#include "domains/ProcTexCity.hpp"
#include "domains/ProcTexCraft.hpp"
#include "domains/ProcTexGeometry.hpp"
#include "domains/ProcTexStylized.hpp"
#include "domains/ProcTexCharacter.hpp"
