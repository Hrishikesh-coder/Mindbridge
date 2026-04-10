# pipeline/orchestrator.py
import uuid
import config

from models.embedder         import Embedder
from models.llm_client       import LLMClient
from memory.episodic_graph   import EpisodicGraph
from memory.semantic_store   import SemanticStore
from memory.procedural_graph import ProceduralGraph

from pipeline.stage1_va_router   import route
from pipeline.stage2_memory      import resolve
from pipeline.stage3_idp         import probe
from pipeline.stage4_generation  import generate
from pipeline.stage5_grounding   import ground
from pipeline.stage6_safety      import check

class MindBridgePipeline:
    def __init__(self):
        print("Loading models (first run may take a minute)...")

        self.embedder   = Embedder()
        self.llm        = LLMClient()

        self.episodic   = EpisodicGraph()
        self.semantic   = SemanticStore(self.embedder)
        self.procedural = ProceduralGraph()

        # NOTE: Seeding is now handled separately via data/seed.py 
        # to ensure fast startup and persistent memory storage.

        print("MindBridge pipeline ready.")

    def run(
        self,
        user_text:  str,
        session_id: str | None = None,
        turn_num:   int        = 0,
    ) -> dict:
        """Process one user message through all 7 stages."""
        
        if not session_id:
            session_id = str(uuid.uuid4())

        # Stage 1: V-A Router (Signal Detection)
        va = route(user_text)

        # Stage 2: Memory Resolve (Context Retrieval)
        memory = resolve(
            session_id  = session_id,
            user_text   = user_text,
            va_result   = va,
            episodic    = self.episodic,
            semantic    = self.semantic,
            procedural  = self.procedural,
        )

        # Stage 3: IDP Detector (Implicit Divergence Probing)
        idp = probe(user_text, self.llm)

        # Stage 4: Empathic Generation
        gen = generate(
            user_text  = user_text,
            va_result  = va,
            memory     = memory,
            idp_result = idp,
            llm        = self.llm,
        )

        # Stage 5: Grounding Guard (Surgical Span Check)
        grounding = ground(gen["raw_response"], memory["docs"])

        # Stage 6: Safety Gate (Crisis Keywords)
        safety = check(user_text, grounding["final_response"])

        # Stage 7: State Update (Graph Evolution)
        self.episodic.add_turn(
            session_id = session_id,
            turn_num   = turn_num,
            user_text  = user_text,
            emotion    = va["emotion"],
            valence    = va["valence"],
            arousal    = va["arousal"],
        )
        
        # Update procedural behavioral profile
        retrieved_tags = list({tag for doc in memory["docs"] for tag in doc.get("tags", [])})
        self.procedural.update(session_id, va["emotion"], retrieved_tags)

        # Select final output based on safety and grounding results
        final_response = (
            safety["escalation_response"]
            if not safety["safe"]
            else grounding["final_response"]
        )

        return {
            "session_id":    session_id,
            "turn_num":      turn_num,
            "response":      final_response,
            "stage_va":      va,
            "stage_memory":  memory,
            "stage_idp":     idp,
            "stage_gen":     gen,
            "stage_ground":  grounding,
            "stage_safety":  safety,
        }

    def close(self):
        self.episodic.close()
        self.procedural.close()