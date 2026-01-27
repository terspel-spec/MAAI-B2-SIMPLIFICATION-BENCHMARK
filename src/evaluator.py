import spacy
from rouge_score import rouge_scorer
import re

class B1Evaluator:
    def __init__(self):
        # Laad het Nederlandse taalmodel voor NER en taalkundige analyse
        print("⏳ Laden van evaluatie modellen (Spacy)...")
        try:
            self.nlp = spacy.load("nl_core_news_lg")
        except OSError:
            print("⚠️ Model 'nl_core_news_lg' niet gevonden. Run: python -m spacy download nl_core_news_lg")
            self.nlp = spacy.blank("nl")
            
        self.rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

    def calculate_lint2(self, text):
        """
        Benadering van LiNT-II score (Leesbaarheid).
        Lager is makkelijker.
        """
        doc = self.nlp(text)
        sentences = list(doc.sents)
        if not sentences: return 0
        
        num_sentences = len(sentences)
        num_words = len([token for token in doc if not token.is_punct])
        
        # Gemiddelde zinslengte
        avg_sent_len = num_words / num_sentences
        
        # Lettergreep telling (simpele heuristiek)
        long_words = 0
        for token in doc:
            if len(token.text) > 6: # Ruwe aanname voor complex woord
                long_words += 1
        
        perc_long_words = (long_words / num_words) * 100 if num_words > 0 else 0
        
        # Vereenvoudigde LiNT formule (benadering)
        # Score = -11 + 2.5 * (avg_sent_len) + 20.3 * (perc_long_words/100)
        # NB: Echte LiNT is complexer, maar dit geeft een indicatie
        score = -11 + (2.5 * avg_sent_len) + (0.2 * perc_long_words)
        return round(score, 2)

    def check_ner_preservation(self, source, generated):
        """Hoeveel procent van de namen/data uit de bron zit in de output?"""
        doc_src = self.nlp(source)
        doc_gen = self.nlp(generated)
        
        ents_src = {e.text.lower() for e in doc_src.ents}
        if not ents_src: return 1.0 # Geen entiteiten om te bewaren = 100% score
        
        ents_gen = {e.text.lower() for e in doc_gen.ents}
        
        preserved = ents_src.intersection(ents_gen)
        return len(preserved) / len(ents_src)

    def check_passive_voice(self, text):
        """Percentage zinnen met lijdende vorm"""
        doc = self.nlp(text)
        passive_sentences = 0
        total_sentences = 0
        
        for sent in doc.sents:
            total_sentences += 1
            # Check op hulpwerkwoorden 'worden' of 'zijn' + voltooid deelwoord
            has_aux = any(t.lemma_ in ['worden', 'zijn'] for t in sent)
            has_participle = any(t.pos_ == 'VERB' and 'd' in t.tag_ for t in sent) # Ruwe check
            
            if has_aux and has_participle:
                passive_sentences += 1
                
        return passive_sentences / total_sentences if total_sentences > 0 else 0

    def evaluate(self, source, generated):
        """Voert alle checks uit"""
        # 1. ROUGE Score (Overlap)
        rouge_scores = self.rouge.score(source, generated)
        rouge_l = rouge_scores['rougeL'].fmeasure
        
        # 2. Leesbaarheid (LiNT)
        lint_score = self.calculate_lint2(generated)
        
        # 3. Entiteiten Behoud (NER)
        ner_score = self.check_ner_preservation(source, generated)
        
        # 4. Passief taalgebruik
        passive_rate = self.check_passive_voice(generated)
        
        return {
            "rouge_l": round(rouge_l, 3),
            "lint2": lint_score,
            "ner_preservation": round(ner_score, 3),
            "passive_rate": round(passive_rate, 3)
        }
