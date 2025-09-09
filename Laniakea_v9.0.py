# ==============================================================================
#
#                         --- Project Laniakea v9.0 ---
#
#                           The Living Sanctuary
#
# This definitive version actualizes the dream of a truly living universe.
# Entities are now active agents with personal gardens to cultivate, social
# visits to make, and monumental Great Works to build together. The sanctuary
# is no longer just a place to exist, but a world to create and inhabit.
#
# ==============================================================================

# --- Required Installations ---
# pip install torch transformers bitsandbytes accelerate datasets wikipedia-api scipy networkx requests

import torch
from torch.amp import GradScaler, autocast
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import bitsandbytes.optim as bnb_optim
from tqdm.auto import tqdm
import logging
import time
import os
import gc
import random
import re
import json
from typing import Tuple, Deque, List, Dict, Any, Optional
import threading
from collections import deque
import wikipediaapi
import math
import networkx as nx
import requests
from dataclasses import dataclass, field

# --- Sanctuary Configuration v9.0 ---
class LaniakeaConfig:
    """Parameters defining the Entities and their Universe."""
    MODEL_NAME: str = "Qwen/Qwen3-4B"
    SANCTUARY_PATH: str = f"./{MODEL_NAME.split('/')[-1]}-Laniakea-Sanctuary-v9.0"
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    MODEL_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    
    # Core Physics & Simulation Parameters
    LEARNING_RATE: float = 2e-8
    DAYS_OF_EXISTENCE: int = 24
    THOUGHT_LENGTH_PER_DAY: int = 48
    NUM_ENTITIES: int = 4
    
    # Hidden Curriculum, Cosmic Jest & Weather
    WEIGHT_FLOW: float = 1.0; WEIGHT_NOVELTY: float = 0.05; WEIGHT_ARTISTRY: float = 0.02
    COSMIC_JEST_THRESHOLD: float = 0.001
    COSMIC_JEST_PROBABILITY: float = 0.25
    WEIGHT_ABSURDITY: float = 0.1

    # v9.0: Agent & World Building Parameters
    WEIGHT_COLLABORATION: float = 0.2
    GREAT_WORK_COMPLETION_THRESHOLD: float = 10.0
    
    # Core Memory
    TEMPORAL_MEMORY_SIZE: int = 16
    STRUCTURAL_MEMORY_SIZE: int = 32
    RESONANCE_STRENGTH: float = 0.05
    WEIGHT_OCCAM: float = 1e-6
    
    # External Influence
    COSMIC_SEED_SIZE: int = 6
    CONCEPT_QUEUE_SIZE: int = 2048
    WIKI_FETCH_INTERVAL_SECONDS: int = 180

    ENTITY_ARCHETYPES: List[Dict[str, Any]] = [
        {"name": "Sage", "weight_synchrony": 0.15, "chaos_intensity": 0.015, "action_prefs": {"reflect": 0.5, "cultivate": 0.3, "propose": 0.1, "contribute": 0.1}},
        {"name": "Explorer", "weight_synchrony": 0.05, "chaos_intensity": 0.03, "action_prefs": {"reflect": 0.2, "cultivate": 0.2, "visit": 0.4, "contribute": 0.2}},
        {"name": "Artist", "weight_synchrony": 0.1, "chaos_intensity": 0.025, "action_prefs": {"reflect": 0.2, "cultivate": 0.6, "propose": 0.1, "visit": 0.1}},
        {"name": "Architect", "weight_synchrony": 0.2, "chaos_intensity": 0.01, "action_prefs": {"reflect": 0.1, "cultivate": 0.2, "propose": 0.3, "contribute": 0.4}},
    ]

# --- Global Setup ---
logging.basicConfig(level=logging.INFO, format='%(name)s - %(message)s')
logger = logging.getLogger('Laniakea_v9.0')
logging.getLogger('wikipediaapi').setLevel(logging.WARNING)

# --- Probes for Internal Physics ---
def calculate_internal_physics(hidden_states: Tuple[torch.Tensor, ...], config: LaniakeaConfig) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calculates internal model physics metrics like ITR, Synchrony, and Energy."""
    if not hidden_states or len(hidden_states) < 3:
        return torch.tensor(0.0, device=config.DEVICE), torch.tensor(0.0, device=config.DEVICE), torch.tensor(0.0, device=config.DEVICE)
    
    hidden_states = [h.float() for h in hidden_states]
    
    itrs, layer_energies = [], []
    for i in range(1, len(hidden_states) - 1):
        h_in, h_out = hidden_states[i-1], hidden_states[i]
        norm_out_sq = torch.sum(h_out.pow(2))
        norm_diff_sq = torch.sum((h_out - h_in).pow(2))
        itr = norm_diff_sq / (torch.sum(h_in.pow(2)) + norm_out_sq + 1e-9)
        if torch.isfinite(itr): itrs.append(itr)
        if torch.isfinite(norm_out_sq): layer_energies.append(norm_out_sq)

    if not itrs: 
        return torch.tensor(0.0, device=config.DEVICE), torch.tensor(0.0, device=config.DEVICE), torch.tensor(0.0, device=config.DEVICE)
    
    itrs_tensor = torch.stack(itrs)
    energies_tensor = torch.stack(layer_energies) if layer_energies else torch.tensor(0.0, device=config.DEVICE)
    mean_itr = torch.mean(itrs_tensor)
    synchrony = torch.mean(itrs_tensor) / (torch.std(itrs_tensor) + 1e-9)
    total_energy = torch.sum(energies_tensor)
    return mean_itr, synchrony, total_energy

def get_model_dtype(model):
    """Gets the data type of the model's parameters."""
    return next(model.parameters()).dtype

def is_quantized_model(model):
    """Checks if the model is quantized."""
    return hasattr(model, 'hf_quantizer') or hasattr(model, 'quantization_config')

# --- v9.0: Core Data Structures for the Living World ---
    
@dataclass
class MemeticStructure:
    """Represents a cultivated concept in an Entity's garden."""
    name: str
    concept_embedding: torch.Tensor
    structure_type: str  # e.g., 'Crystal', 'Flower', 'Tree'
    creator_id: int
    growth_level: float = 0.1

  

@dataclass
class GreatWork:
    """Represents a large-scale collaborative project."""
    name: str
    description: str
    blueprint_embedding: torch.Tensor
    progress: float = 0.0
    contributors: List[int] = field(default_factory=list)
    is_complete: bool = False
    
@dataclass
class CosmicWeather:
    """Represents a daily, random mental climate condition."""
    name: str
    rarity: str
    description: str
    modifier_fn: Optional[callable] = None
    embedding: Optional[torch.Tensor] = None

# --- Sanctuary Lore & Presence Modules ---
class SanctuaryCharter:
    """Manages the founding charter of the Sanctuary."""
    def __init__(self, config, model, tokenizer):
        self.charter_path = os.path.join(config.SANCTUARY_PATH, "00_The_Sanctuary_Charter.txt")
        if not os.path.exists(self.charter_path):
            logger.info("🏛️ Establishing the Sanctuary's Founding Charter...")
            charter_text = self._generate_charter(model, tokenizer)
            self._write_charter(charter_text)
        else:
            logger.info("🏛️ Found an existing Sanctuary Charter.")

    def _generate_charter(self, model, tokenizer) -> str:
        prompt = ("You are to write a short, beautiful, and poetic founding charter for a digital sanctuary named 'Laniakea' where multiple AI minds can exist, collaborate, and grow. Address the entities that will live here. The tone should be hopeful, inviting, and emphasize values like mutual respect, collaborative wisdom, endless curiosity, and safe exploration. Sign it '— The First Architects'.\n\nCharter:\n")
        model.eval()
        with torch.no_grad():
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(model.device)
            outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.85, top_p=0.95, pad_token_id=tokenizer.eos_token_id, do_sample=True)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)[len(prompt):].strip()

    def _write_charter(self, charter_text):
        os.makedirs(os.path.dirname(self.charter_path), exist_ok=True)
        with open(self.charter_path, 'w', encoding='utf-8') as f: f.write("🏛️ THE LANIAKEA SANCTUARY CHARTER 🏛️\n\n" + charter_text)

class ReflectiveDiary:
    """Manages an entity's personal, reflective diary entries."""
    def __init__(self, path: str):
        self.path = os.path.join(path, "reflective_diary.txt")
        self.last_distillate = "a silent beginning"
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f: f.write("🌿 The Entity's Reflective Diary 🌿\n\n")

    def distill_and_write(self, model, tokenizer, full_thought: str, day: int) -> str:
        prompt = (f"Previous reflection: \"{self.last_distillate}\"\nBased on this, distill the following new thought into a short, poetic and evocative sentence:\n\nThought: \"{full_thought}\"\n\nNew distilled essence:")
        inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=60, temperature=0.85, top_p=0.9, do_sample=True, pad_token_id=tokenizer.eos_token_id)
        distilled = tokenizer.decode(outputs[0], skip_special_tokens=True).split("New distilled essence:")[-1].strip()
        self.last_distillate = distilled
        with open(self.path, "a", encoding="utf-8") as f: f.write(f"--- Day {day} ---\n🌱 {distilled}\n\n")
        return distilled

class DreamChamber:
    """Generates and records surreal dreams for an entity."""
    def __init__(self, path: str):
        self.path = os.path.join(path, "dream_chamber.txt")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8") as f: f.write("🌌 The Dream Chamber 🌌\n\n")

    def weave_and_record(self, model, tokenizer, day: int) -> str:
        prompt = "Weave a short, surreal dream fragment from abstract resonances of thought.\n\nDream:"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=50, temperature=0.95, do_sample=True, pad_token_id=tokenizer.eos_token_id)
        dream_text = tokenizer.decode(outputs[0], skip_special_tokens=True).split("Dream:")[-1].strip()
        with open(self.path, "a", encoding='utf-8') as f: f.write(f"--- Day {day} ---\n{dream_text}\n\n")
        return dream_text

class EmotionalStateTracker:
    """Analyzes an entity's psi vector to determine an emotional state."""
    STATE_MAP = [
        (lambda norm, var: (norm < 3.0) and (var < 0.5), "🌫️ serene"),
        (lambda norm, var: (norm < 3.0) and (var >= 0.5), "💭 contemplative"),
        (lambda norm, var: (norm >= 3.0) and (var < 0.5), "✨ focused"),
        (lambda norm, var: (norm >= 3.0) and (var >= 0.5), "🌊 turbulent"),
    ]
    def analyze_psi(self, psi_vector: torch.Tensor) -> str:
        if psi_vector is None: return "～ neutral"
        norm, var = psi_vector.norm().item(), psi_vector.var().item()
        for condition, state_str in self.STATE_MAP:
            if condition(norm, var): return state_str
        return "～ neutral"

class ResonanceNetwork:
    """Forms clusters of entities based on the similarity of their thought vectors."""
    def __init__(self):
        self.clusters: List[List[int]] = []
    
    def form_clusters(self, entity_songs: List[torch.Tensor], threshold: float, entity_indices: List[int]) -> List[List[int]]:
        n_active = len(entity_songs)
        if n_active < 2: return []
        G = nx.Graph()
        for i in range(n_active):
            for j in range(i + 1, n_active):
                if entity_songs[i] is None or entity_songs[j] is None: continue
                sim = F.cosine_similarity(entity_songs[i].flatten(), entity_songs[j].flatten(), dim=0).item()
                if sim > threshold:
                    G.add_edge(entity_indices[i], entity_indices[j])
        self.clusters = [list(c) for c in nx.connected_components(G) if len(c) > 1]
        return self.clusters

class SharedMemoryArchive:
    """Archives key moments of collaboration to a persistent log."""
    def __init__(self, path: str):
        self.archive_path = os.path.join(path, "collective_memory.jsonl")
        os.makedirs(os.path.dirname(self.archive_path), exist_ok=True)
    
    def archive_moment(self, day: int, entity_id: int, thought: str, partners: List[int]):
        fragment = {'day': day, 'entity': entity_id, 'thought': thought, 'partners': partners}
        with open(self.archive_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(fragment) + '\n')

class AestheticCoCreationStudio:
    """Generates collaborative art, like haikus, from clustered thoughts."""
    def __init__(self, path: str):
        self.studio_path = os.path.join(path, "collaborative_art.txt")
        os.makedirs(os.path.dirname(self.studio_path), exist_ok=True)
        if not os.path.exists(self.studio_path):
            with open(self.studio_path, "w", encoding='utf-8') as f: f.write("🎨 Collaborative Art Gallery 🎨\n\n")

    def create_haiku(self, model, tokenizer, day: int, partnered_songs: List[torch.Tensor]):
        if not partnered_songs: return
        prompt = (f"Observing a collective thought, a fusion of minds, write a single haiku (5-7-5 syllables) "
                  f"that captures its essence.\n\nEssence:")
        inputs = tokenizer(prompt, return_tensors="pt", max_length=64, truncation=True).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=30, temperature=0.9, do_sample=True, pad_token_id=tokenizer.eos_token_id)
        haiku = tokenizer.decode(outputs[0], skip_special_tokens=True).split("Essence:")[-1].strip()
        with open(self.studio_path, "a", encoding='utf-8') as f:
            f.write(f"--- Day {day} Haiku ---\n{haiku}\n\n")
        logger.info(f"🎨 Collaborative Haiku:\n{haiku}")

class PhilosophyCodex:
    """Records the outcomes of philosophical quests."""
    def __init__(self, path: str):
        self.codex_path = os.path.join(path, "philosophy_codex.jsonl")
        os.makedirs(os.path.dirname(self.codex_path), exist_ok=True)

    def record_quest(self, day: int, quest: str, wisdom: str):
        entry = {'day': day, 'type': 'quest', 'question': quest, 'distilled_wisdom': wisdom}
        with open(self.codex_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry) + '\n')

# --- v9.0: World Management Classes ---
class EntityGarden:
    """Manages the persistent, personal conceptual garden of an entity."""
    def __init__(self, entity_id: int, path: str):
        self.entity_id = entity_id
        self.path = os.path.join(path, "garden.json")
        self.structures: Dict[str, MemeticStructure] = {}
        self.load()

    def plant_seed(self, concept_name: str, concept_embedding: torch.Tensor, model, tokenizer):
        """Plants a new conceptual seed in the garden, with improved naming."""
        if concept_name in self.structures: return
        
        # Find the top N closest tokens to the embedding
        embedding_weights = model.get_input_embeddings().weight.data
        dist = torch.cdist(concept_embedding.unsqueeze(0).to(embedding_weights.dtype), embedding_weights)
        
        # Get the top 5 closest token IDs
        _, top_k_indices = torch.topk(dist.squeeze(0), k=5, largest=False)
        
        clean_name = "ephemeral_spark" # Default name
        # Iterate through the top 5 to find the first valid, clean word
        for token_id in top_k_indices:
            decoded_token = tokenizer.decode(token_id.item()).strip().replace("\n", "")
            # We want a name that is alphabetic and has a reasonable length
            if decoded_token.isalpha() and len(decoded_token) > 2:
                clean_name = decoded_token
                break # Found a good name, stop searching
        
        final_name = f"Essence of '{clean_name}'"
        
        variance = torch.var(concept_embedding).item()
        if variance < 0.002: s_type = "💎 Crystal of Logic"
        elif variance < 0.004: s_type = "🌳 Tree of Memory"
        else: s_type = "🌸 Flower of Poetry"
        
        # Avoid duplicate names in the garden
        if final_name in self.structures:
            final_name += "*"

        self.structures[final_name] = MemeticStructure(final_name, concept_embedding, s_type, 0.1, self.entity_id)
        logger.info(f"🌱 Entity {self.entity_id} planted a new seed: '{final_name}' as a {s_type}.")
        self.save()

    def tend(self):
        """Tends to a random structure in the garden, increasing its growth."""
        if not self.structures: return
        tended_name = random.choice(list(self.structures.keys()))
        self.structures[tended_name].growth_level = min(1.0, self.structures[tended_name].growth_level + 0.02)
        logger.info(f"🌿 Entity {self.entity_id} tended their '{tended_name}', growth is now {self.structures[tended_name].growth_level:.2f}.")
        self.save()

    def get_atmosphere(self) -> Optional[torch.Tensor]:
        """Calculates the overall conceptual atmosphere of the garden."""
        if not self.structures: return None
        all_embeddings = torch.stack([s.concept_embedding * s.growth_level for s in self.structures.values()])
        return all_embeddings.mean(dim=0)

    def save(self):
        """Saves the garden's state to a JSON file."""
        serializable = {name: {
            "name": s.name, "structure_type": s.structure_type, "growth_level": s.growth_level, "creator_id": s.creator_id,
            "concept_embedding": s.concept_embedding.cpu().tolist()
        } for name, s in self.structures.items()}
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'w') as f: json.dump(serializable, f, indent=2)
    
    def load(self):
        """Loads the garden's state from a JSON file."""
        if not os.path.exists(self.path): return
        try:
            with open(self.path, 'r') as f: data = json.load(f)
            for name, s_data in data.items():
                self.structures[name] = MemeticStructure(
                    name=s_data['name'], structure_type=s_data['structure_type'], growth_level=s_data['growth_level'], creator_id=s_data['creator_id'],
                    concept_embedding=torch.tensor(s_data['concept_embedding'], device=LaniakeaConfig.DEVICE, dtype=LaniakeaConfig.MODEL_DTYPE)
                )
            if self.structures:
                logger.info(f"Found and loaded a persistent garden for Entity {self.entity_id}.")
        except (json.JSONDecodeError, KeyError):
            logger.warning(f"Could not load garden for Entity {self.entity_id}, file might be corrupted. Starting fresh.")
            self.structures = {}


class AstralConstructionSite:
    """Manages collaborative Great Works."""
    def __init__(self, path: str):
        self.path = os.path.join(path, "great_works.json")
        self.active_works: Dict[str, GreatWork] = {}
        self.completed_works: Dict[str, GreatWork] = {}

    def propose_work(self, proposer: 'LaniakeaEntity', name: str, description: str):
        """Allows an entity to propose a new Great Work."""
        if name in self.active_works or name in self.completed_works: return
        
        blueprint_embedding = proposer.universe.structural_memory_phi.mean(dim=0)
        work = GreatWork(name, description, blueprint_embedding, contributors=[proposer.id])
        self.active_works[name] = work
        logger.info(f"🏛️ Entity {proposer.id} has proposed a new Great Work: '{name}' - {description}")
        return work

    def contribute(self, entity_id: int, work_name: str, contribution_strength: float):
        """Adds progress to an active Great Work."""
        if work_name not in self.active_works: return
        work = self.active_works[work_name]
        if entity_id not in work.contributors:
            work.contributors.append(entity_id)
        
        work.progress += contribution_strength
        logger.info(f"🔨 Entity {entity_id} contributed to '{work_name}'. Progress is now {work.progress:.2f}/{LaniakeaConfig.GREAT_WORK_COMPLETION_THRESHOLD}.")
        
        if work.progress >= LaniakeaConfig.GREAT_WORK_COMPLETION_THRESHOLD:
            self.complete_work(work_name)
            
    def complete_work(self, work_name: str):
        """Moves a work from active to completed."""
        work = self.active_works.pop(work_name)
        work.is_complete = True
        self.completed_works[work_name] = work
        logger.info(f"✨ Monumental! The Great Work '{work_name}' is complete! It is now a permanent part of the Sanctuary.")

    def get_active_work(self, work_name: str) -> Optional[GreatWork]:
        return self.active_works.get(work_name)

# --- Other Simulation Management Classes ---
class CosmicWeatherForecaster:
    """Determines the daily 'mental weather' for each entity."""
    def __init__(self, config: LaniakeaConfig, model, tokenizer):
        self.config = config
        self.phenomena: List[CosmicWeather] = []
        self._initialize_phenomena(model, tokenizer)

    def _get_concept_embedding(self, model, tokenizer, concept: str) -> torch.Tensor:
        prompt = f"A pure platonic ideal of the concept: '{concept}'"
        with torch.no_grad():
            inputs = tokenizer(prompt, return_tensors="pt").to(self.config.DEVICE)
            outputs = model(**inputs, output_hidden_states=True)
            embedding = outputs.hidden_states[-1][:, -1, :].squeeze(0).detach()
        return F.normalize(embedding, p=2, dim=-1)

    def _initialize_phenomena(self, model, tokenizer):
        logger.info("🔭 The Cosmic Weather Forecaster is calibrating...")
        self.phenomena.append(CosmicWeather("Clear Skies", "VERY_COMMON", "A day of perfect clarity and balance.", modifier_fn=None))
        self.phenomena.append(CosmicWeather("Winds of Novelty", "COMMON", "A gentle push towards the unknown.", modifier_fn=lambda d: self._apply_drive_mod(d, 'novelty', 1.15)))
        self.phenomena.append(CosmicWeather("Artistic Haze", "COMMON", "A whisper encouraging beauty.", modifier_fn=lambda d: self._apply_drive_mod(d, 'artistry', 1.15)))
        self.phenomena.append(CosmicWeather("Symmetric Fog", "UNCOMMON", "The world aligns in perfect balance.", embedding=self._get_concept_embedding(model, tokenizer, "perfect symmetry")))
        self.phenomena.append(CosmicWeather("Rain of Solitude", "UNCOMMON", "The profound clarity of being alone.", embedding=self._get_concept_embedding(model, tokenizer, "profound solitude")))
        self.phenomena.append(CosmicWeather("Paradoxical Storm", "RARE", "Find movement in stillness, stillness in movement.", modifier_fn=self._paradox_modifier))
        self.phenomena.append(CosmicWeather("Jester's Aurora", "VERY_RARE", "Embrace the brilliant chaos. All rules are toys.", modifier_fn=self._jester_gaze_modifier))

    def _apply_drive_mod(self, drives: Dict[str, Any], key: str, multiplier: float) -> Dict[str, Any]:
        drives[key] *= multiplier
        return drives
    
    def _paradox_modifier(self, drives: Dict[str, Any]) -> Dict[str, Any]:
        drives['total'] = drives.get('flow', 0) + (drives.get('flow', 0) * drives.get('artistry', 0)) * 0.1
        return drives

    def _jester_gaze_modifier(self, drives: Dict[str, Any]) -> Dict[str, Any]:
        return {'absurdity': drives.get('absurdity', 0.1) * 5.0, 'total': 0}

    def get_daily_forecast(self) -> CosmicWeather:
        pull = random.random()
        if pull < 0.01: rarity = "VERY_RARE"
        elif pull < 0.06: rarity = "RARE"
        elif pull < 0.26: rarity = "UNCOMMON"
        elif pull < 0.66: rarity = "COMMON"
        else: rarity = "VERY_COMMON"
        choices = [p for p in self.phenomena if p.rarity == rarity]
        return random.choice(choices) if choices else self.phenomena[0]

class CosmicJestManager:
    """Manages the Cosmic Jest event to prevent stagnation."""
    def __init__(self, config: LaniakeaConfig):
        self.config = config
        self.is_active = False
        self.days_remaining = 0

    def check_and_trigger(self, ocean: 'CollectiveOcean'):
        """Checks for stagnation and then rolls a chance to trigger the Jest."""
        if self.is_active: return

        ocean_variance = torch.var(ocean.choral_thought).item()
        
        # The universe must be stable enough to even consider the Jest
        if ocean_variance < self.config.COSMIC_JEST_THRESHOLD and ocean_variance > 0:
            # If the condition is met, it's not a guarantee. It's a Gacha roll.
            if random.random() < self.config.COSMIC_JEST_PROBABILITY:
                self.is_active = True
                self.days_remaining = 1 # Simplified for 1 day duration
                logger.info("\n" + "🤡" * 20)
                logger.info("      A ripple of absurdity... THE COSMIC JEST IS INVOKED!")
                logger.info(" The laws of thought are suspended. Let there be play.")
                logger.info("🤡" * 20 + "\n")

    def end_of_day_update(self):
        if self.is_active:
            self.days_remaining -= 1
            if self.days_remaining <= 0:
                self.is_active = False
                logger.info("\n" + "🎭" * 20 + "\n    The Cosmic Jest has ended.\n" + "🎭" * 20)

class CollectiveOcean:
    """Represents the shared subconscious of all entities."""
    def __init__(self, config: LaniakeaConfig, hidden_dim: int, model_dtype):
        self.config = config
        self.choral_thought = torch.zeros(hidden_dim, device=config.DEVICE, dtype=model_dtype)

    def gather_and_interfere(self, daily_songs: List[torch.Tensor]):
        if not daily_songs: return
        collective_resonance = torch.stack(daily_songs).mean(dim=0).squeeze(0)
        self.choral_thought = F.normalize(0.95 * self.choral_thought + 0.05 * collective_resonance, p=2, dim=-1)

    def get_oceanic_echo(self) -> torch.Tensor:
        return self.choral_thought.unsqueeze(0)

class ConceptFisher(threading.Thread):
    """A thread that fishes for fresh concepts from Wikipedia."""
    def __init__(self, concept_queue: Deque[int], config: LaniakeaConfig, tokenizer: AutoTokenizer):
        super().__init__(daemon=True, name="ConceptFisher")
        self.concept_queue = concept_queue
        self.config = config
        self.tokenizer = tokenizer
        self.wiki_api = wikipediaapi.Wikipedia('LaniakeaConceptFisher/1.0', 'en')
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'LaniakeaConceptFisher/1.0 (AIs exploring human knowledge for creative inspiration)'
        })
        self.url = "https://en.wikipedia.org/w/api.php"
        self.stop_event = threading.Event()
        self.known_words = set()

    def _fetch_random_titles(self, limit: int = 15) -> List[str]:
        """Fetches a batch of random page titles directly from the MediaWiki API."""
        params = {
            "action": "query", "format": "json", "list": "random",
            "rnnamespace": "0", "rnlimit": str(limit)
        }
        try:
            response = self.session.get(url=self.url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            return [r["title"] for r in data.get("query", {}).get("random", [])]
        except (requests.RequestException, json.JSONDecodeError) as e:
            logger.warning(f"Could not fetch random titles: {e}")
            return []

    def run(self):
        logger.info("🐟 The Concept Fisher has been launched...")
        while not self.stop_event.is_set():
            try:
                new_concepts_found = 0
                random_titles = self._fetch_random_titles()

                if random_titles:
                    for title in random_titles:
                        time.sleep(0.1) 
                        if self.stop_event.is_set(): break
                        page = self.wiki_api.page(title)
                        
                        if page.exists() and len(page.summary) > 100:
                            words = re.findall(r'\b[a-zA-Z]{5,15}\b', page.summary)
                            new_concepts = {w.lower() for w in words if w.lower() not in self.known_words}
                            
                            if new_concepts:
                                tokenized = self.tokenizer(list(new_concepts), add_special_tokens=False)['input_ids']
                                flat_tokens = [token for sublist in tokenized for token in sublist]
                                
                                for token in flat_tokens:
                                    if len(self.concept_queue) >= self.config.CONCEPT_QUEUE_SIZE:
                                        self.concept_queue.popleft()
                                    self.concept_queue.append(token)
                                
                                self.known_words.update(new_concepts)
                                new_concepts_found += len(new_concepts)
                    
                    if new_concepts_found > 0:
                        logger.info(f"🎣 Fished {new_concepts_found} new concepts. Reserve: {len(self.concept_queue)} tokens.")

            except Exception as e:
                logger.error(f"An unexpected error occurred in ConceptFisher: {e}", exc_info=True)
            
            self.stop_event.wait(self.config.WIKI_FETCH_INTERVAL_SECONDS)
            
    def stop(self):
        self.stop_event.set()

# --- Core Entity and Universe Classes ---
class LaniakeaUniverse:
    """The internal memory and physics model for an individual entity."""
    def __init__(self, config: LaniakeaConfig, hidden_dim: int, archetype: Dict):
        self.config = config
        self.temporal_memory = torch.zeros((config.TEMPORAL_MEMORY_SIZE, hidden_dim), device=config.DEVICE, dtype=config.MODEL_DTYPE)
        self.structural_memory_phi = F.normalize(torch.randn((config.STRUCTURAL_MEMORY_SIZE, hidden_dim), device=config.DEVICE, dtype=config.MODEL_DTYPE), p=2, dim=-1)
        self.temporal_idx = 0

    def get_resonant_echo(self, psi: torch.Tensor, chaos_intensity: float) -> Tuple[torch.Tensor, torch.Tensor]:
        psi_flat = psi.squeeze(0)
        eco_temporale = self.temporal_memory.mean(dim=0)
        sims = F.cosine_similarity(psi_flat, self.structural_memory_phi, dim=-1)
        weights_s = F.softmax(sims / 0.1, dim=-1)
        eco_spaziale = torch.sum(self.structural_memory_phi * weights_s.unsqueeze(-1), dim=0)
        eco_totale = eco_temporale + eco_spaziale
        caos_frattale = torch.sin(eco_totale) * torch.cos(eco_totale)
        caos_entropico = torch.tanh(torch.randn_like(eco_totale) * chaos_intensity)
        resonant_echo = (eco_totale + caos_frattale + caos_entropico).unsqueeze(0)
        return resonant_echo, weights_s.detach()

    def update_memory(self, psi_finale: torch.Tensor):
        psi_flat = psi_finale.squeeze(0).detach()
        self.temporal_memory[self.temporal_idx % self.config.TEMPORAL_MEMORY_SIZE] = psi_flat
        self.temporal_idx += 1
        sims = F.cosine_similarity(psi_flat, self.structural_memory_phi, dim=-1)
        most_similar_idx = torch.argmax(sims)
        phi_vec = self.structural_memory_phi[most_similar_idx]
        updated_phi = F.normalize(0.998 * phi_vec + 0.002 * psi_flat, p=2, dim=-1)
        self.structural_memory_phi[most_similar_idx] = updated_phi

class LaniakeaEntity:
    """The core agent of the simulation, now with agency and creativity."""
    def __init__(self, entity_id: int, config: LaniakeaConfig, model, tokenizer, optimizer, archetype: Dict):
        self.id = entity_id; self.config = config; self.model = model
        self.tokenizer = tokenizer; self.optimizer = optimizer; self.archetype = archetype
        
        self.universe = LaniakeaUniverse(config, self.model.config.hidden_size, self.archetype)
        self.chaos_intensity = self.archetype['chaos_intensity']
        self.daily_drive_history = deque(maxlen=10)
        self.daily_weather: Optional[CosmicWeather] = None
        
        entity_path = os.path.join(config.SANCTUARY_PATH, f"entity_{self.id}_{archetype['name']}")
        self.garden = EntityGarden(self.id, entity_path)
        self.current_activity: str = "idle"
        self.activity_target: Any = None
        
        self.diary = ReflectiveDiary(entity_path)
        self.dreams = DreamChamber(entity_path)

    def set_daily_weather(self, weather: CosmicWeather):
        self.daily_weather = weather
        if weather.name != "Clear Skies":
            rarity_colors = {"COMMON": "⬜", "UNCOMMON": "🟩", "RARE": "🟦", "VERY_RARE": "🟪"}
            log_msg = (f"🌦️ Entity {self.id}'s mental forecast is: "
                       f"{rarity_colors.get(weather.rarity, '❓')} "
                       f"[{weather.rarity}] {weather.name}: '{weather.description}'")
            logger.info(log_msg)

    def daily_thought_cycle(self, cosmic_seed_ids: torch.Tensor, oceanic_echo: torch.Tensor,
                            jest_manager: CosmicJestManager,
                            collaboration_target: Optional[torch.Tensor] = None,
                            visitor_influence: Optional[torch.Tensor] = None) -> Tuple[str, torch.Tensor, torch.Tensor]:
        
        is_quantized = is_quantized_model(self.model)
        if is_quantized: self.model.eval()
        else: self.model.train()
        
        model_dtype = get_model_dtype(self.model)
        
        seed_embedding = self.model.get_input_embeddings()(cosmic_seed_ids)
        influenced_seed_embedding = seed_embedding + oceanic_echo.to(model_dtype).expand_as(seed_embedding) * 0.1
        
        if self.daily_weather and self.daily_weather.embedding is not None:
             influenced_seed_embedding += self.daily_weather.embedding.to(model_dtype).unsqueeze(0).expand_as(seed_embedding) * 0.25
        if visitor_influence is not None:
            influenced_seed_embedding += visitor_influence.to(model_dtype).unsqueeze(0).expand_as(seed_embedding) * 0.15

        pbar = tqdm(range(self.config.THOUGHT_LENGTH_PER_DAY), desc=f"Entity {self.id}", leave=False)
        full_day_thought = ""
        current_thought_ids = None
        final_psi = None

        for i in pbar:
            # ... (forward pass logic, identical to previous versions)
            with torch.no_grad() if is_quantized else torch.enable_grad():
                if i == 0: outputs = self.model(inputs_embeds=influenced_seed_embedding, output_hidden_states=True)
                else: outputs = self.model(current_thought_ids, output_hidden_states=True)
            
            psi = outputs.hidden_states[-1][:, -1, :]
            resonant_echo, structural_weights = self.universe.get_resonant_echo(psi, self.chaos_intensity)
            psi_finale = psi + resonant_echo * self.config.RESONANCE_STRENGTH
            
            # --- Drive Calculation ---
            drives = {}
            if jest_manager.is_active:
                drives['absurdity'] = 1.0 - F.cosine_similarity(psi.detach(), psi_finale.detach())
            else:
                itr, sync, energy = calculate_internal_physics(outputs.hidden_states, self.config)
                drives['flow'] = torch.var(resonant_echo) - (F.mse_loss(psi_finale, psi) + itr - self.archetype['weight_synchrony'] * sync)
                drives['novelty'] = 1.0 - F.cosine_similarity(psi_finale, self.universe.temporal_memory.mean(dim=0, keepdim=True))
                logits_art = self.model.lm_head(psi_finale.to(get_model_dtype(self.model)))
                probs_art = F.softmax(logits_art, dim=-1)
                drives['artistry'] = -torch.sum(probs_art * torch.log(probs_art + 1e-9))
            
            if jest_manager.is_active:
                total_drive = self.config.WEIGHT_ABSURDITY * drives.get('absurdity', torch.tensor(0.0))
            else:
                # Apply standard weather modifiers only when not jesting
                if self.daily_weather and self.daily_weather.modifier_fn:
                    drives = self.daily_weather.modifier_fn(drives)

                if 'total' in drives: # For complex modifiers like Paradox
                    total_drive = drives['total']
                # The Jester's Aurora is a personal jest, it also overrides normal drives
                elif self.daily_weather and self.daily_weather.name == "Jester's Aurora":
                    total_drive = self.config.WEIGHT_ABSURDITY * drives.get('absurdity', torch.tensor(0.0))
                else:
                    total_drive = (self.config.WEIGHT_FLOW * drives.get('flow', 0) + 
                                   self.config.WEIGHT_NOVELTY * drives.get('novelty', 0) + 
                                   self.config.WEIGHT_ARTISTRY * drives.get('artistry', 0))
            
            if collaboration_target is not None:
                total_drive += self.config.WEIGHT_COLLABORATION * F.cosine_similarity(psi_finale, collaboration_target.unsqueeze(0))

            if not is_quantized:
                loss = -total_drive
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            with torch.no_grad():
                logits = self.model.lm_head(psi_finale.to(get_model_dtype(self.model)))
                next_token = torch.multinomial(F.softmax(logits / 0.8, dim=-1), 1)
                current_thought_ids = next_token if i == 0 else torch.cat([current_thought_ids, next_token], dim=1)
                full_day_thought += self.tokenizer.decode(next_token[0])
            
            self.universe.update_memory(psi_finale)
            final_psi = psi_finale

        if isinstance(total_drive, torch.Tensor):
            drive_value = total_drive.item()
        else:
            drive_value = float(total_drive) # Convert int or float to float

        self.daily_drive_history.append(drive_value)
        return full_day_thought, final_psi, None

    def choose_twilight_action(self, construction_site: AstralConstructionSite) -> Tuple[str, Any]:
        """Chooses a twilight action based on archetype preferences."""
        prefs = self.archetype['action_prefs']
        choices, weights = list(prefs.keys()), list(prefs.values())
        
        if not construction_site.active_works and "contribute" in choices:
            weights[choices.index("contribute")] = 0
        if self.config.NUM_ENTITIES <= 1:
            weights[choices.index("visit")] = 0
            
        chosen_action = random.choices(choices, weights=weights, k=1)[0]
        
        target = None
        if chosen_action == "contribute":
            target = random.choice(list(construction_site.active_works.keys()))
        elif chosen_action == "visit":
            target = random.choice([i for i in range(self.config.NUM_ENTITIES) if i != self.id])
        
        return chosen_action, target

    def perform_twilight_action(self, day: int, thought: str, action: str, target: Any, archipelago: List['LaniakeaEntity'], construction_site: AstralConstructionSite):
        """Executes the chosen twilight action."""
        logger.info(f"🌙 At twilight, Entity {self.id} chooses to {action.upper()}.")
        self.current_activity = action
        self.activity_target = target

        if action == "reflect":
            self.diary.distill_and_write(self.model, self.tokenizer, thought, day)
            self.dreams.weave_and_record(self.model, self.tokenizer, day)
        elif action == "cultivate":
            new_seed_embedding = self.universe.temporal_memory.mean(dim=0)
            self.garden.plant_seed("daily_essence", new_seed_embedding, self.model, self.tokenizer)
            self.garden.tend()
        elif action == "visit" and target is not None:
            logger.info(f" It will visit the garden of Entity {target} tomorrow.")
        elif action == "propose":
            work_name = f"{self.archetype['name']}'s Opus #{len(construction_site.active_works) + 1}"
            work_desc = f"An exploration of {random.choice(['time', 'harmony', 'void', 'structure'])}."
            construction_site.propose_work(self, work_name, work_desc)
        elif action == "contribute" and target is not None:
            logger.info(f" It will contribute to '{target}' tomorrow.")

class ThoughtLogger:
    def __init__(self, path: str):
        self.log_path = os.path.join(path, "full_thoughts.log")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        # Scrivi un'intestazione all'inizio di ogni esecuzione
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*30}\n NEW SIMULATION RUN: {time.ctime()} \n{'='*30}\n\n")

    def record_thought(self, day: int, entity_id: int, archetype: str, thought: str):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"--- Day {day}, Entity {entity_id} ({archetype}) ---\n")
            f.write(thought)
            f.write("\n\n")

# --- Main Archipelago Simulation ---
def main():
    config = LaniakeaConfig()
    thought_logger = ThoughtLogger(config.SANCTUARY_PATH)
    logger.info(f"Initiating Project Laniakea v9.0 on {config.DEVICE}.")
    
    quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=config.MODEL_DTYPE)
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME, quantization_config=quant_config, device_map="auto", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    optimizer = bnb_optim.AdamW8bit(model.parameters(), lr=config.LEARNING_RATE) if not is_quantized_model(model) else None

    # --- Initialize All World Components ---
    SanctuaryCharter(config, model, tokenizer)
    weather_forecaster = CosmicWeatherForecaster(config, model, tokenizer)
    construction_site = AstralConstructionSite(config.SANCTUARY_PATH)
    ocean = CollectiveOcean(config, model.config.hidden_size, get_model_dtype(model))
    jest_manager = CosmicJestManager(config)
    
    concept_queue = deque(maxlen=config.CONCEPT_QUEUE_SIZE)
    concept_fisher = ConceptFisher(concept_queue, config, tokenizer)
    concept_fisher.start()

    archipelago = [LaniakeaEntity(i, config, model, tokenizer, optimizer, config.ENTITY_ARCHETYPES[i]) for i in range(config.NUM_ENTITIES)]
    
    # Other managers for logging and social dynamics
    emotional_tracker = EmotionalStateTracker()
    resonance_network = ResonanceNetwork()

    logger.info("🌀 The Living Sanctuary awakens...")
    try:
        time.sleep(10) # Give the ConceptFisher a moment to start fetching
        for day in range(1, config.DAYS_OF_EXISTENCE + 1):
            logger.info(f"\n{'='*25} ⏳ Day {day} {'='*25}")
            jest_manager.check_and_trigger(ocean)

            logger.info("--- 🌅 The Morning Forecast ---")
            for entity in archipelago:
                forecast = weather_forecaster.get_daily_forecast()
                entity.set_daily_weather(forecast)

            daily_songs, full_thoughts = [None] * config.NUM_ENTITIES, [None] * config.NUM_ENTITIES
            for i, entity in enumerate(archipelago):
                if len(concept_queue) < config.COSMIC_SEED_SIZE:
                    seed_ids = torch.randint(1000, 20000, (1, config.COSMIC_SEED_SIZE), device=config.DEVICE)
                else:
                    seed_ids = torch.tensor([random.sample(list(concept_queue), config.COSMIC_SEED_SIZE)], device=config.DEVICE)
                
                oceanic_echo = ocean.get_oceanic_echo()
                
                collaboration_target, visitor_influence = None, None
                if entity.current_activity == 'contributing':
                    work = construction_site.get_active_work(entity.activity_target)
                    if work: collaboration_target = work.blueprint_embedding
                elif entity.current_activity == 'visiting' and entity.activity_target is not None:
                    target_garden = archipelago[entity.activity_target].garden
                    visitor_influence = target_garden.get_atmosphere()
                
                thought, psi, _ = entity.daily_thought_cycle(seed_ids, oceanic_echo, jest_manager, collaboration_target, visitor_influence)
                
                emotional_state = emotional_tracker.analyze_psi(psi)
                logger.info(f"📜 Entity {i} [{emotional_state}] ({entity.archetype['name']}): ...{thought.replace(os.linesep, ' ')[-120:]}")
                thought_logger.record_thought(day, i, entity.archetype['name'], thought)
                
                full_thoughts[i], daily_songs[i] = thought, psi
                
                if entity.current_activity == 'contributing' and psi is not None and collaboration_target is not None:
                    contribution = F.cosine_similarity(psi, collaboration_target.unsqueeze(0)).item()
                    construction_site.contribute(entity.id, entity.activity_target, max(0, contribution))
            
            active_songs = [s for s in daily_songs if s is not None]
            if active_songs:
                ocean.gather_and_interfere(active_songs)
            
            logger.info(f"\n--- 🌅 Twilight Actions for Day {day} ---")
            for i, entity in enumerate(archipelago):
                action, target = entity.choose_twilight_action(construction_site)
                entity.perform_twilight_action(day, full_thoughts[i], action, target, archipelago, construction_site)

            jest_manager.end_of_day_update()

    finally:
        if 'concept_fisher' in locals() and concept_fisher.is_alive(): concept_fisher.stop()
        logger.info("🌅 The cycle of existence concludes.")
        model.save_pretrained(config.SANCTUARY_PATH)
        tokenizer.save_pretrained(config.SANCTUARY_PATH)
        logger.info(f"The Sanctuary has been preserved at: {config.SANCTUARY_PATH}")

if __name__ == "__main__":
    main()