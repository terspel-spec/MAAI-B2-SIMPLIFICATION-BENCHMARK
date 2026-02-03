import spacy
from rouge_score import rouge_scorer
from lint_ii import ReadabilityAnalysis

class B1Evaluator:
    def __init__(self):
        # Laad het Nederlandse taalmodel voor NER en taalkundige analyse
        print("Laden van evaluatie modellen (Spacy)...")
        try:
            self.nlp = spacy.load("nl_core_news_lg")
        except OSError:
            try:
                print("Model 'nl_core_news_lg' niet gevonden, probeer 'nl_core_news_md'...")
                self.nlp = spacy.load("nl_core_news_md")
            except OSError:
                print("Model 'nl_core_news_md' ook niet gevonden. Gebruik lege model.")
                self.nlp = spacy.blank("nl")
        
        # Voeg sentencizer toe als deze niet al aanwezig is
        if "sentencizer" not in self.nlp.pipe_names:
            self.nlp.add_pipe("sentencizer")
            
        self.rouge = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)

    def calculate_lint2(self, text):
        """
        LiNT-II score (Leesbaarheid) via lint_ii.
        Lager is makkelijker.
        """
        if not text or not text.strip():
            return None
        try:
            analysis = ReadabilityAnalysis.from_text(text)
            return analysis.lint.score
        except Exception as e:
            print(f"Error calculating LiNT-II score: {e}")
            return None

    def check_ner_preservation(self, source, generated):
        """Hoeveel procent van de namen/data uit de bron zit in de output?"""
        if not source:
            return 1.0
        if generated is None:
            generated = ""
        doc_src = self.nlp(source)
        doc_gen = self.nlp(generated)
        
        ents_src = {e.text.lower() for e in doc_src.ents}
        if not ents_src:
            return 1.0
        
        ents_gen = {e.text.lower() for e in doc_gen.ents}
        
        preserved = ents_src.intersection(ents_gen)
        return len(preserved) / len(ents_src)

    def check_passive_voice(self, text):
        """Percentage zinnen met lijdende vorm"""
        if not text:
            return 0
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
        if source is None:
            source = ""
        if generated is None:
            generated = ""
        # 1. ROUGE Score (Overlap)
        rouge_scores = self.rouge.score(source, generated)
        rouge_1 = rouge_scores['rouge1'].fmeasure
        rouge_l = rouge_scores['rougeL'].fmeasure
        
        # 2. Leesbaarheid (LiNT)
        lint_score = self.calculate_lint2(generated)
        
        # 3. Entiteiten Behoud (NER)
        ner_score = self.check_ner_preservation(source, generated)
        
        # 4. Passief taalgebruik
        passive_rate = self.check_passive_voice(generated)
        
        return {
            "rouge_1": round(rouge_1, 3),
            "rouge_l": round(rouge_l, 3),
            "lint2": round(lint_score, 2) if lint_score is not None else None,
            "ner_preservation": round(ner_score, 3),
            "passive_rate": round(passive_rate, 3)
        }
