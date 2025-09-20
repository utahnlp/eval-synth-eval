from random import shuffle
import re

from utils import *

# # # # HELPER FUNCTIONS # # # #
def extract_yes_no(s):
    return re.sub(r'[^a-z ]','',s.split('\n')[0].lower()).title()+'.'

def accept(*args, **kwargs):
    return True

# from tfidf import score_question, average_tfidf
def best_q_tfidf(instance, questions_answers):
    scores = [score_question(instance, q) for q, a in questions_answers]

    qas = zip(questions_answers, scores)
    qas = sorted(qas, key=(lambda __s : __s[-1]))

    q_a, _ = qas[0]   
    return q_a

def ranked_qs_tfidf(instance, questions_answers):
    scores = [score_question(instance, q) for q, a in questions_answers]

    qas = zip(questions_answers, scores)
    qas = sorted(qas, key=(lambda __s : __s[-1]))

    return [(q,a) for (q, a), *_ in qas]


#PoLL workflow is based on https://arxiv.org/abs/2404.18796
'''
This is a meta-workflow which runs the same workflow on a panel of models and then aggregates the outputs of each model
'''
from models import load_model
def _PoLL   (
                workflow=(lambda *args, **kwargs : None), workflow_args=[], workflow_kwargs=[], 
                models= None, 
                aggregator=(lambda outputs : None)
            ):
    
    if models is None:
        models = [
                    load_model("mistral"),
                    load_model("llama2"),
                ]

    def aggregated_workflow(messages:Conversation, instance):
        outputs =   [
                        workflow(messages.branch(model), instance, *workflow_args, **workflow_kwargs)
                        for model in models
                    ]
        return aggregator(outputs)
    return aggregated_workflow


# # # # # # # # # # # # # # # # #
# # # # STRING  WORKFLOWS # # # #
# # # # # # # # # # # # # # # # #
def string_workflow(workflow):
    def verified_workflow(messages:Conversation, s):
        assert isinstance(s, str), "This workflow takes a string"
        return workflow(messages, s)
    return verified_workflow

def _detect_coherence(correct=False):
    @string_workflow
    def workflow(messages:Conversation, sentence:str):
        response = messages.query(f"Is \"{sentence}\" a coherent sentence, without logical contradictions, grammatical errors, or any other mistakes? It is acceptable for the sentence to be factually incorrect or implausible, but not for it to be incoherent. Answer Yes or No only, without commentary.")
        coherent = "yes" in response.lower()
        if not correct:
            return coherent
        if coherent:
            return sentence
        return messages.query("Rewrite the sentence, without changing the meaning, to avoid any mistakes you detected. Respond with only the sentence, without quotes or commentary.")
    return workflow

def _detect_coherence_fewshot():
    from random import shuffle
    prompt_wrap = (lambda s : f"Is \"{s}\" a coherent passage, without logical contradictions, grammatical errors, unusual wording, or any other mistakes? It is acceptable for the passage to be factually incorrect or implausible, but not for it to be incoherent. Your answer must begin with Yes or No.")
    fewshot_data =  [
                        (
                            "Frederic Ogden Nash (August 19, 1902 – May 19, 1971) was a renowned American poet, known for his light verse. He wrote over 500 pieces, showcasing his unique rhyming schemes. Nash's work was celebrated for its humor, earning him the title of the country's foremost producer of humorous poetry.",
                            "Yes, this passage is coherent.",
                        ),
                        (
                            """Robin, Batman's vigilante partner, has been a widely recognized supporting character for many years. Bill Finger stated that he wanted to include Robin because Batman didn't have anyone to talk to, and it got a little tiresome always having him think. The first Robin, Dick Grayson, was introduced in 1940. In the 1970s, he finally grew up, went off to college, and became the hero Nightwing. A second Robin, Jason Todd, appeared in the 1980s. In the stories, he was eventually badly beaten and then killed in an explosion set by the Joker, but was later revived. He adopted the Joker's old persona, the Red Hood, and became an antihero vigilante with qualms about using firearms or deadly force. Carrie Kelley, the first female Robin to appear in Batman stories, was the final Robin in the continuity of Frank Miller's graphic novels "The Dark Knight Returns" and "The Dark Knight Strikes Again", fighting alongside an aging Batman in stories set out of the mainstream continuity.""",
                            """No, this sentence has a logical contradiction, since "an antihero vigilante" and "qualms about using firearms or deadly force" are contradictory. Additionally, "with qualms" is an unusual wording.""",
                        ),
                        (
                            """A semiconductor diode is a device typically made from a single p–n junction. At the junction of a p-type and an n-type semiconductor, a depletion region forms where current conduction is enhanced by the presence of mobile charge carriers. When the device is "forward biased" (connected with the p-side at higher electric potential than the n-side), this depletion region shrinks, allowing for increased conduction, while only limited current can be achieved when the diode is "reverse biased" and thus the depletion region expands.""",
                            """Yes, this passage is coherent, even though it is not factually correct.""",
                        ),
                        (
                            """Eddington believed he had identified an algebraic basis for fundamental physics, which he termed "E-numbers" (representing a certain group – a Clifford algebra). These effectively incorporated spacetime into a higher-dimensional structure. While his theory has long been overlooked by the general physics community, similar algebraic notions underlie many modern attempts at a grand unified theory. Moreover, Eddington's emphasis on the values of the fundamental constants, and specifically upon dimensionless numbers derived from them, is nowadays a central concern of physics. In particular, he predicted a number of hydrogen atoms in the Universe 136 × 2256 ≈ 1.57 1079, or equivalently the half of the total number of particles protons + electrons. He completed this line of research before his death in 1944; his book "Fundamental Theory" was published posthumously in 1948.""",
                            """No, it is unusual that his work "was published posthumously" when he "completed this line of research before his death". While not inherently logically contradictory, it is very unusual to not give more details about this. """,
                        ),
                        (
                            """By the time he became emperor, he had chronic gout and could walk. He met challenges with impulsive cruelty, persecuting the nobility and ordering an orgy of torture; blinding was a favored punishment for crimes real or imagined. He filled the senior court and state positions with nonentities. Within months, the land laws of Basil II were dropped, under pressure from the Anatolian aristocracy. "Devoid of any semblance of moral fiber," he would grant any concession. Favoritism failed to win him friends, and he persecuted the nobility when he felt threatened by conspiracy. The start of the decline of the Byzantine Empire has been linked to Constantine's accession to the throne. His reign has been described as "an unmitigated disaster," "a break up of the system," and causing "a collapse of the military power of the Empire.\" """,
                            "No, it is unusual wording to mention that he could walk, since it is assumed that people can walk. If this is meant to highlight that he could still walk despite his chronic gout, this should be reworded to something like \"he had chronic gout, but could still walk.\".",
                        ),
                        (
                            """Barrymore starred in Jamie Babbit's film "The Stand In". It was set to premiere at the Tribeca Film Festival in April 2020, but was cancelled due to the COVID-19 pandemic. On September 14, 2020, Barrymore premiered a syndicated daytime talk show, "The Drew Barrymore Show". On March 11, 2021, Barrymore took a hiatus from acting.""",
                            "Yes, this passage is coherent.",
                        ),
                        (
                            """Islamic economic institutes are known for their intellectual freedom, and according to Muhammad Akram Khan, they allow criticism of the ideas or policies of their founding leaders or governments. The Centre for Research in Islamic Economics, an organ of the Jeddah University in Saudi Arabia, for example, "allows publication of any work that aligns with the orthodox thinking of the influential" Saudi religious leadership. Despite "tall talk about ijtehad", Islamic economists "are eager" to suggest innovative ideas that conform to religious orthodoxy.""",
                            "Yes, this passage is coherent, even though it is not factually correct."
                        ),
                        (
                            """In 1968, the Atlantic-Richfield Company discovered oil at Prudhoe Bay on the Arctic coast, catapulting the issue of land ownership into headlines. To alleviate the difficulty of drilling at such a remote location and transporting the oil to the lower 48 states, the oil companies proposed building a pipeline to carry the oil across Alaska to the port of Valdez. At Valdez, the oil would be loaded onto tankers and shipped to the contiguous states. The plan was approved, and a permit to construct the pipeline, which would cross lands involved in the land claims dispute, was granted after the Native claims were settled.""",
                            """Yes, this passage is coherent."""
                        ),
                        (
                            """In 1122, the Jürchen Jin dynasty took the Southern Capital of the Liao dynasty, and the remaining Khitans fled in two groups to the west. One group led by Xiao Gan fled to Xia where they set up a short-lived Xi dynasty that lasted only five months before Gan died at the hands of his own troops. The other group, led by Yelü Dashi, joined Emperor Tianzuo of Liao at the Xia border. In the early summer of 1123, Dashi was captured by the Jin and forced to lead them to Tianzuo's camp, where Tianzuo and one son were captured. Tianzuo sought refuge with Chongzong, who initially agreed to provide refuge but later declared himself a vassal of Jin in 1124 after receiving warnings from the Jurchens.""",
                            """No, this is self-contradictory, because if "Tianzuo and one son were captured", then how could it be that "Tianzuo sought refuge with Chongzong"?""",
                        ),
                        (
                            """The initial marketing of the film was done by TriStar Pictures, which presented the film in a vague, dramatic fashion with emphasis on the action sequences. The trailer did not score well with test audiences. When Schwarzenegger saw the trailer, he felt it diminished the film's potential, and made contact with Peter Guber, his friend who was the head of Sony Pictures which owned TriStar, to work out how to improve the film's marketing. Guber brought in the firm of Cimarron-Bacon-O’Brien, which had done trailers for "The Empire Strikes Back" and "The Terminator", to produce a new trailer, focusing more on the action-oriented parts of "Total Recall" with emphasis on Schwarzenegger's role. The new trailer was much more successful with test audiences, and translated to a strong box office performance on its first three days of opening.""",
                            """No, this is self-contradictory, because "vague, dramatic" contradicts "emphasis on the action sequences".""",
                        ),
                    ]
    @string_workflow
    def workflow(messages:Conversation, sentence:str):
        shuffle(fewshot_data)
        for fewshot_sentence, coherence_judgement in fewshot_data:
            messages.append(Message(USER, prompt_wrap(fewshot_sentence)))
            messages.append(Message(ASSISTANT, coherence_judgement))
        response = messages.query(prompt_wrap(sentence))
        return "yes" in response.lower()
    return workflow

def _detect_coherent_passage():
    def workflow(messages:Conversation, passage:str):
        response = messages.query(f"Is \"{passage}\" a coherent passage? It is acceptable for the passage to be factually incorrect or implausible, but not for it to be incoherent. Your answer must begin with Yes or No.")
        return "yes" in response.lower()
    return workflow

def _detect_requires_implication():
    def workflow(messages:Conversation, instance):
        og_passage = instance['sentence1']
        question = instance['sentence2']

        query_text = f"Consider the following passage:\n{og_passage}\n\nDoes the question \"{question}\" require some understanding of implications of the passage (not just the text of the passage itself) in order to answer it?"
        response = messages.query(query_text)
        return "yes" == response.lower()[:3]
    return workflow

def _detect_requires_implication_fewshot():    
    prompt_wrap = lambda og_p, q : f"Consider the following passage:\n{og_p}\n\Is the question \"{q}\" relevant to the passage and does it require some understanding of consequences of the passage (not just the text of the passage itself) in order to answer it? Your answer must begin with Yes or No."
    
    fewshot_data =  [
                        (
                            """On offense, Abdul-Jabbar was a dominant low-post threat. In contrast to other low-post specialists like Wilt Chamberlain, Artis Gilmore or Shaquille O'Neal, Abdul-Jabbar was a relatively slender player, standing tall but weighing only (though in his latter years the Lakers listed Abdul-Jabbar's weight as). However, he made up for his relative lack of bulk by showing textbook finesse, strength and was famous for his ambidextrous skyhook shot. It contributed to his high.559 field goal accuracy, making him the eighth-most accurate scorer of all time and a feared clutch shooter. Abdul-Jabbar was also quick enough to run the Showtime fast break led by Magic Johnson and was well-conditioned, standing on the hardwood an average 36.8 minutes. In contrast to other big men, Abdul-Jabbar also could reasonably hit his free throws, finishing with a career 72% average.""",
                            "Did Abdul-Jabbar's slender physique give him an advantage in certain aspects of his game?",
                            "No, this question only requires reading the text itself (not making any inferences), since the passage clearly lists the advantages that Abdul-Jabbar had from his slender physique."
                        ),
                        (
                            """Another major breakthrough, whose originators were once thought to be crazy, is the mixing of ethnic cuisines. It is not at all uncommon to find raw fish listed next to tortillas on the same menu. Ethnic crossovers also occur when distinct elements meet in a single recipe. This country is, after all, a huge melting pot. Why should its cooking not illustrate the American transformation of diversity into unity?""",
                            "Can people order a combination of sushi and tacos at the same restaurant?",
                            "No, this question does not require the reader to read the text, since it is a question about common knowledge."
                        ),
                        (
                            """Because it is resistant to corrosion, nickel was occasionally used as a substitute for decorative silver. Nickel was also occasionally used in some countries after 1859 as a cheap coinage metal (see above), but in the later years of the 20th century, it was replaced by cheaper stainless steel (i.e. iron) alloys, except in the United States and Canada.""",
                            #"Can nickel coins from the United States and Canada be considered collectible items?", #llama output
                            "Can nickel coins from outside the United States and Canada be considered rare collectible items?", #edited
                            "Yes, this question requires reading the text to realize that, outside the United States and Canada, Nickel was replaced by steel alloys for coinmaking, and requires understanding the implications that nickel coins from outside the United States and Canada will be old, and thus collectible."
                        ),
                        (
                            "In combating Marcion, orthodox apologists conceded that Judaism was an incomplete and inferior religion to Christianity, while also defending the Jewish scriptures as canonical. The Church Father Tertullian (155 – 240 AD) had a particularly intense personal dislike towards the Jews and argued that the Gentiles had been chosen by God to replace the Jews, because they were worthier and more honorable. Origen of Alexandria (184 – 253) was more knowledgeable about Judaism than any of the other Church Fathers, having studied Hebrew, met Rabbi Hillel the Younger, consulted and debated with Jewish scholars, and been influenced by the allegorical interpretations of Philo of Alexandria. Origen defended the canonicity of the Old Testament and defended Jews of the past as having been chosen by God for their merits. Nonetheless, he condemned contemporary Jews for not understanding their own Law, insisted that Christians were the \"true Israel\", and blamed the Jews for the death of Christ. He did, however, maintain that Jews would eventually attain salvation in the final \"apocatastasis\".",
                            "Would Tertullian have been happy to share a meal with a Jew?", # from condaqa
                            "Yes, this question requires reading the text to realize that Tertullian disliked Jews and understanding the implication that Tertullian will not want to be around them, and thus will not want to share a meal with one."
                        ),
                        (
                            "Robin, Batman's vigilante partner, has been a widely recognized supporting character for many years. Bill Finger stated that he wanted to include Robin because \"Batman didn't have anyone to talk to, and it got a little tiresome always having him thinking.\" The first Robin, Dick Grayson, was introduced in 1940. In the 1970s he finally grew up, went off to college and became the hero Nightwing. A second Robin, Jason Todd, appeared in the 1980s. In the stories he was eventually badly beaten and then killed in an explosion set by the Joker, but was later revived. He used the Joker's old persona, the Red Hood, and became an antihero vigilante with no qualms about using firearms or deadly force. Carrie Kelley, the first female Robin to appear in Batman stories, was the final Robin in the continuity of Frank Miller's graphic novels \"The Dark Knight Returns\" and \"The Dark Knight Strikes Again\", fighting alongside an aging Batman in stories set out of the mainstream continuity.",
                            "Would a criminal worry about dying if they had an encounter with Red Hood?", # from condaqa
                            "Yes, this question requires reading the text to realize that Red Hood was an antihero vigilante and understanding the implication that a vigilante will not care about the legal process when fighting, and thus may decide to kill a criminal right away."
                        ),
                        (
                            "Professor X is for a time the unknowing host of the evil psionic entity Onslaught, the result of a previous battle with Magneto. In that battle, Magneto uses his powers to rip out the adamantium bonded to Wolverine's skeleton, and a furious Xavier wipes Magneto's mind, leaving him in a coma. From the psychic trauma of Xavier using his powers so violently and the mixing of Magneto's and Xavier's repressed anger, Onslaught is born. Onslaught wreaks havoc, destroying much of Manhattan, until many of Marvel's superheroes—including the Avengers, the Fantastic Four and the Hulk—destroy him. Xavier is left without his telepathy and, overcome with guilt, leaves the X-Men and is incarcerated for his actions. He later returns to the X-Men after ', in which he is shocked by the cruel act of being turned over to the mutant-hating Bastion, following a clash with the sentient Cerebro and a team of impostor X-Men.",
                            "If Wolverine visits Xavier after these events, can Xavier speak to him without opening his mouth?", # from condaqa
                            "Yes, this question requires the reader must read that Xavier is left without his telepathy and to realize the implication that without telepathy, one must open their mouth to speak."
                        ),
                        (
                            """With the advent of the Industrial Revolution, goods produced by slavery became less important to the British economy. Added to this was the cost of suppressing regular slave rebellions. With support from the British abolitionist movement, Parliament enacted the Slave Trade Act in 1807, which abolished the slave trade in the empire. In 1808, Sierra Leone Colony was designated an official British colony for freed slaves. Parliamentary reform in 1832 saw the influence of the West India Committee decline. The Slavery Abolition Act, passed the following year, abolished slavery in the British Empire on 1 August 1834, finally bringing the Empire into line with the law in the UK (with the exception of the territories administered by the East India Company and Ceylon, where slavery was ended in 1844). Under the Act, slaves were granted full emancipation after a period of four to six years of \"apprenticeship\". Facing further opposition from abolitionists, the apprenticeship system was abolished in 1838. The British government compensated slave-owners.""",
                            "Was slavery made illegal in the territories administered by the East India Company in 1834?",
                            "No, this question can be answered just by reading the passage, which says that in East India Company territories, slavery was made illegal in 1844."
                        ),
                        (
                            """Smith's career was cut short by the Great Depression, which nearly put the recording industry out of business, and the advent of sound in film, which spelled the end of vaudeville. She never stopped performing, however. The days of elaborate vaudeville shows were over, but Smith continued touring and occasionally sang in clubs. In 1929, she appeared in a Broadway musical, \"Pansy\". The play was a flop; top critics said she was its only asset.""",
                            "Did Smith sing in clubs after Vaudeville?",
                            "No, this question can be answered just from reading the passage, without any understanding of implications, just by recognizing that the question has a lot of words in common with the passage."
                        ),   
                        (
                            """During the late 19th century the British also gained control of the north coast of Borneo, where Dutch rule had never been established. Development on the Peninsula and Borneo were generally separate until the 19th century. The eastern part of this region (now Sabah) was under the nominal control of the Sultan of Sulu, who later became a vassal of the Spanish East Indies. The rest was the territory of the Sultanate of Brunei. In 1841, British adventurer James Brooke helped the Sultan of Brunei suppress a revolt, and in return received the title of raja and the right to govern the Sarawak River District. In 1846, his title was recognised as hereditary, and the "White Rajahs" began ruling Sarawak as a recognised independent state. The Brookes expanded Sarawak at the expense of Brunei.""", 
                            "Can you safely visit the north coast of Borneo without worrying about colonial-era restrictions?", 
                            "No, this passage does not reference colonial-era restrictions, so answering this question would rely solely on outside knowledge."
                        ),
                        (
                            """Costs of disability pensions are steadily growing in Western countries, mainly in Europe and the United States. It was reported that, in the UK, expenditure on disability pensions accounted for 0.9% of gross domestic product (GDP) in 1980; two decades later it had reached 2.6% of GDP. Several studies have reported a link between increased absence from work due to sickness and elevated risk of future disability pension.""",
                            "Does regular attendance at work increase the likelihood of career advancement opportunities?",
                            "No, this passage is about the link between absences and disability pensions. Even though it is plausible that there is a link in advancement opportunities, any question about it would rely solely on outside knowledge."
                        ),
                        (
                            "On 16 February 1959, Castro was sworn in as Prime Minister of Cuba. In April, he visited the U.S. on a charm offensive where President Dwight D. Eisenhower would not meet with him, but instead sent Vice President Richard Nixon, whom Castro instantly disliked. After meeting Castro, Nixon described him to Eisenhower as: \"The one fact we can be sure of is that Castro has those indefinable qualities which made him a leader of men. Whatever we may think of him he is going to be a great factor in the development of Cuba and very possibly in Latin American affairs generally. He seems to be sincere. He is either incredibly naive about Communism or under Communist discipline-my guess is the former...His ideas as to how to run a government or an economy are less developed than those of almost any world figure I have met in fifty countries. But because he has the power to lead...we have no choice but at least try to orient him in the right direction\".",
                            "Given Nixon's feelings toward Castro, and vice versa, if Nixon had won the presidency in 1960, is it plausible that not only would the Bay of Pigs invasion never have happened, but that Cuba would not choose to harbor Soviet nuclear weapons?", # from condaqa
                            "Yes, this question requires the reader to read the passage to understand how Nixon and Castro act within the passage, and answer questions about what this implies for how they would act in real-world events."
                        ),
                        (
                            "In 778, he led the Neustrian army across the Western Pyrenees, while the Austrasians, Lombards, and Burgundians passed over the Eastern Pyrenees. The armies met at Saragossa and Charlemagne received the homage of the Muslim rulers, Sulayman al-Arabi and Kasmin ibn Yusuf, but the city did not fall for him. Indeed, Charlemagne faced the toughest battle of his career. The Muslims forced him to retreat. He decided to go home since he could not trust the Basques, whom he had subdued by conquering Pamplona. He turned to leave Iberia, but as he was passing through the Pass of Roncesvalles one of the most famous events of his reign occurred. The Basques attacked and destroyed his rearguard and baggage train. The Battle of Roncevaux Pass, though less a battle than a skirmish, left many famous dead, including the seneschal Eggihard, the count of the palace Anselm, and the warden of the Breton March, Roland, inspiring the subsequent creation of the Song of Roland (\"La Chanson de Roland\").",
                            "Would Charlemagne likely have been willing to go alone to meet with the Basques?", # from condaqa
                            "Yes this is question is relevant because it requires the reader to read the passage to understand Charlemagne's relationship with the Basques and realize what that implies for how he would behave in a different situation."
                        )

                    ]

    def workflow(messages:Conversation, instance, num_tokens_container=None):

        shuffle(fewshot_data)
        
        og_passage = instance['sentence1']
        question = instance['sentence2']

        for fewshot_passage, fewshot_question, judgement in fewshot_data:
            messages.append(Message(USER, prompt_wrap(fewshot_passage, fewshot_question)))
            messages.append(Message(ASSISTANT, judgement))

        response = messages.query(prompt_wrap(og_passage, question), num_tokens_container=num_tokens_container)
        return "yes" == response.lower()[:3]
    return workflow

# # # # PARAPHRASE DETECTION WORKFLOWS # # # #
def detection_workflow(workflow):
    """
    These workflows should take a utils.Conversation object and a dict instance with at least the keys "original sentence" and "edited sentence"
    """
    def verified_workflow(messages:Conversation, instance):
        assert "original sentence" in instance, "Make sure your instance contains the key \"original sentence\"!"
        assert "edited sentence" in instance, "Make sure your instance contains the key \"edited sentence\"!"
        return workflow(messages, instance)
    return verified_workflow

def _detect_paraphrase_by_entailment():
    def query_text(a, b):
        return  f"Does \"{a}\" entail \"{b}\"? Answer Yes or No only, without commentary."
    @detection_workflow
    def workflow(messages:Conversation, instance):
        sentences = [instance['original sentence'], instance['edited sentence']]
        shuffle(sentences)
        query1, query2 = query_text(*sentences), query_text(*sentences[::-1])

        response1 = messages.query(query1, extract_yes_no)
        response2 = messages.query(query2, extract_yes_no)

        return (response1 == response2 == "Yes.")
    return workflow

def _detect_paraphrase_by_paraphrase():
    def query_text(text):
        return  f"Paraphrase the following sentence into your own words: {text}"
    @detection_workflow
    def workflow(messages, instance):
        sentences = [instance['original sentence'], instance['edited sentence']]
        shuffle(sentences)
        query1, query2 = query_text(sentences[0]), query_text(sentences[-1])

        messages.query(query1)
        messages.query(query2)
        response = messages.query("Do the two original sentences that you paraphrased have the same meaning? Answer Yes or No only, without commentary.", extract_yes_no)

        return (response == "Yes.")
    return workflow

# # # # # # # # # # # # # # # # # # # 
# # # # GENERATION  WORKFLOWS # # # #
# # # # # # # # # # # # # # # # # # #

def generation_workflow(workflow):
    """
    These workflows should take a utils.Conversation object and a dict instance with the keys "original sentence" and "original cue"
    """
    def verified_workflow(messages:Conversation, instance):
        assert "original sentence" in instance, "Make sure your instance contains the key \"original sentence\"!"
        assert "original cue" in instance, "Make sure your instance contains the key \"original cue\"!"
        return workflow(messages, instance)
    return verified_workflow

# # # # PARAPHRASE GENERATION WORKFLOWS # # # #
def _generate_paraphrase_with_check(verify_paraphrase_pipeline=(lambda instance : True)):
    @generation_workflow
    def workflow(messages:Conversation, instance):

        og_sentence = instance['original sentence']
        og_cue      = instance['original cue'     ]
        query_text = (
f"""Rewrite the sentence "{og_sentence}", such that the new sentence you construct has the same meaning as the original, but does not include the negation word "{og_cue}". Make sure the sentence is coherent.
Your rewrite must not use words such as "no", "not", "never", or  a replacement word that starts with un-, dis-, im-, in-, il- etc., but still has the same meaning as the original sentence.
"""
)
        edit_sentence = messages.query(query_text)
        if og_cue in edit_sentence or not verify_paraphrase_pipeline({**instance, **{'edited sentence':edit_sentence}}):
            edit_sentence = messages.query(f"""You did not follow the directions. Write a sentence which has the same meaning as "{og_sentence}" but which does not contain "{og_cue}".""")
        return edit_sentence
    return workflow

def _check_same_meaning():
    def workflow(messages:Conversation, instance):
        og_sentence = instance['original sentence']
        edited_sentence = instance['edited sentence']
        same_meaning = messages.query(f"Consider the following pair of sentences \"{og_sentence}\" and \"{edited_sentence}\". Do the two sentences have the same meaning? Answer Yes or No only, without commentary.", extract_yes_no)
        return same_meaning == "Yes."
    return workflow

def _detect_paraphrase():

    det_paraphrase = load_workflow("detect_paraphrase_by_paraphrase")
    def workflow(messages:Conversation, instance):
        coherent, paraphrase = messages.branch(), messages.branch()

        og_sentence = instance['original sentence']
        og_cue = instance['original cue']
        edited_sentence = instance['edited sentence']

        paraphrase_check = det_paraphrase(paraphrase, {'original sentence':og_sentence, 'edited sentence':edited_sentence})

        coherent_response = coherent.query(f"Sentence: {edited_sentence}\n\nIs the sentence coherent and consistent with itself? Please start your answer with either \"yes\" or \"no\".")

        return paraphrase_check and coherent_response.lower()[:3] == "yes"
    return workflow

def _generate_paraphrase_with_genie():
    filterer = load_workflow("detect_paraphrase")
    def workflow(messages:Conversation, instance):
        filter, messages = messages.branch(), messages.branch()
        og_passage = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue = instance['original cue']
        query_text = (
        f"""Rewrite the sentence "{og_sentence}", such that the new sentence you construct has the same meaning as the original, but does not include the negation word "{og_cue}". Make sure the sentence is coherent. Your rewrite must not use words such as "no", "not", "never", or  a replacement word that starts with un-, dis-, im-, in-, il- etc., but still has the same meaning as the original sentence.""")
        edited_sentences = messages.query(query_text, n=8)
        
        final_sentence = edited_sentences[0]
        for edit_sentence in edited_sentences:
            if filterer(filter, {**instance, **{'edited sentence':edit_sentence}}):
                final_sentence = edit_sentence
                break

        return final_sentence
    return workflow

# # # # AFFIRMATIVE EDIT GENERATION WORKFLOWS
def _generate_affirmative_by_non_paraphrase():

    from models import load_model
    is_paraphrase = Pipeline(load_model("llama2"), load_workflow("detect_paraphrase_by_entailment"))
    make_coherent = Pipeline(load_model("llama2"), load_workflow("coherence", correct=True))


    @generation_workflow
    def workflow(messages:Conversation, instance):
        og_sentence = instance['original sentence']
        og_cue      = instance['original cue'     ]
        negated_phrase = messages.query(
f"""In the sentence "{og_sentence}", what word or phrase is negated by "{og_cue}"? Respond with just the word or phrase, without quotation marks or commentary."""
)
        edit_sentence = messages.query(
f"""Rewrite the original sentence "{og_sentence}" such that "{negated_phrase}" is no longer negated by "{og_cue}". Your rewriten sentence must have a different meaning than the original sentence, with as few changes as possible to accomplish the required edit, but ensure that the resuulting sentence is coherent and self-consistent.
You may decide to simply remove a negation prefix from the negating word.
Respond with just the new sentence, without quotation marks or commentary, making sure that the sentence is coherent."""
)
        og_cue_in_edit_sentence = og_cue in edit_sentence
        edit_sentence_is_paraphrase, paraphrase_check_conversation = is_paraphrase({**instance, **{'edited sentence':edit_sentence}})
        print("checked for paraphrase: ", paraphrase_check_conversation)
        if og_cue_in_edit_sentence or edit_sentence_is_paraphrase:
            edit_sentence = messages.query(f"""You did not follow the directions. Write a sentence which removes "{og_cue}" from the original sentence, such that the meaning is changed by removing the negation.""")


        coherent_sentence, coherent_sentence_conversation =  make_coherent(edit_sentence)

        print("checked for coherence: ", coherent_sentence_conversation)

        return coherent_sentence

    return workflow

def _generate_affirmative_by_make_coherent():
    import re
    @generation_workflow
    def workflow(messages:Conversation, instance):
        og_passage = instance['original passage']
        og_cue     = instance['original cue']
        passage_without_cue = re.sub(r"\b" + og_cue + r"\b", "", og_passage)
        return messages.query(f"Make as few changes as possible to the following passage to ensure it is grammatical, coherent, and self-consistent, without changing the meaning or using the word \"{og_cue}\" or any synonym. Respond with just the edited passage, without quotes or commentary:\n{passage_without_cue}")
    
    return workflow

def _generate_affirmative_by_remove_one_word():
    import re
    @generation_workflow
    def workflow(messages:Conversation, instance):
        og_passage = instance['original passage']
        cue        = instance['original cue']
        passage_without_cue = re.sub(r"\b" + cue + r"\b", "", og_passage).replace('  ',' ')
        messages.append(Message(USER, f"Removing one word, change the meaning of the following passage:\n{og_passage}"))
        messages.append(Message(ASSISTANT, passage_without_cue))
        return messages.query(f"I like that you removed the negation cue \"{cue}\"! This changes the meaning. Make one more pass over the passage and make as few changes as possible to make the whole passage grammatical, coherent, and consistent to removing the meaning of the word \"{cue}\"")
    
    return workflow

def _generate_affirmative_by_remove_one_word_then_filter():
    import re

    is_paraphrase = load_workflow("detect_paraphrase_by_entailment")
    is_coherent = load_workflow("detect_coherence_fewshot")
    def verify_coherent_and_not_paraphrase(messages:Conversation, instance):
        edited_sentence = get_edited_sentence(instance)
        return  (
                    not is_paraphrase   (
                                            messages.branch(),
                                            {**instance, **{'edited sentence':edited_sentence}}
                                        ) 
                    and 
                    is_coherent         (
                                            messages.branch(), 
                                            instance['sentence1']
                                        )
                )


    @generation_workflow
    def workflow(messages:Conversation, instance):
        messages, filtering_messages = messages.branch(), messages.branch()
        og_passage = instance['original passage']
        cue        = instance['original cue']
        passage_without_cue = re.sub(r"\b" + cue + r"\b", "", og_passage).replace('  ',' ')
        messages.append(Message(USER, f"Removing one word, change the meaning of the following passage:\n{og_passage}"))
        messages.append(Message(ASSISTANT, passage_without_cue))
        affirmative_edited_passages = messages.query(f"I like that you removed the negation cue \"{cue}\"! This changes the meaning. Make one more pass over the passage and make as few changes as possible to make the whole passage grammatical, coherent, and consistent to removing the meaning of the word \"{cue}\"", n=10)

        for affirmative_edited_passage in affirmative_edited_passages:
            if verify_coherent_and_not_paraphrase(filtering_messages.branch(), {**instance, **{"sentence1":affirmative_edited_passage}}):
                break #break to return that one
        return affirmative_edited_passage #whatever one was last selected will be returned
    
    return workflow

def _detect_affirmative():
    def workflow(messages:Conversation, instance):
        og_passage = instance["original passage"]
        og_cue = instance["original cue"]
        edited_passage = instance["edited passage"]

        coherent, affirmative = messages.branch(), messages.branch()

        coherent_response = coherent.query(f"Passage: {edited_passage}\n\nIs the passage coherent and consistent with itself? Please start your answer with either \"yes\" or \"no\".")
        affirmative.query(f"Negation Cue: {og_cue}\n\nPlease identify what the inversion of this negation would be.")
        affirmative_response = affirmative.query(f"Passage: {og_passage}\n\nEdited Passage: {edited_passage}\n\nNow identify if the edited passage changes the original to use the include or represent the affirmative version of the negation cue. Please start your answer with either \"yes\" or \"no\".")

        return "yes" in affirmative_response.lower() and "yes" in coherent_response.lower()
    
    return workflow

def _generate_affirmative_genie():
    filterer = load_workflow("detect_affirmative")
    system_message = "Given the passage and the negation cue, identify what is being negated."

    def workflow(messages: Conversation, instance):
        messages, filtering = messages.branch(), messages.branch()

        og_passage = instance["original passage"]
        cue = instance["original cue"]

        messages.append(Message(SYSTEM, system_message))

        messages.query(f"Passage: {og_passage}\n\nNegation Cue: {cue}")
        messages.query(f"Now identify what the inversion of the negation cue \"{cue}\" would be with respect to the subject of the negation.", n=8)
        edited_passages = messages.query("Now change the original passage so that the inversion of the negation is represented in place of the negation. Make sure the whole passage remains coherent. Please return just the edited passage.")

        final_passage = edited_passages[0]
        for passage in edited_passages:
            if filterer(filtering.branch(), {**instance, **{"edited passage":passage}}):
                final_passage = passage
                break
        
        return final_passage

    return workflow

# # # # SCOPE EDIT GENERATION WORKFLOWS
def _generate_scope_by_affirmative_then_add_one_word():
    import re
    from random import choice
    @generation_workflow
    def workflow(messages:Conversation, instance):

        og_passage = instance['original passage']
        og_sentence = instance['original sentence']
        cue        = instance['original cue']

        if 'PassageEditID' in instance.keys() and instance['PassageEditID'] == 3 and 'sentence1' in instance.keys():
            affirmative_edited_passage = instance['sentence1'] 
        else:

            affirmative_messages = messages.branch()
            scope_messages = messages.branch()
            affirmative_workflow = load_workflow("generate_affirmative_by_remove_one_word")
            affirmative_edited_passage = affirmative_workflow(affirmative_messages, instance)
            messages = scope_messages
            instance['sentence1'] = affirmative_edited_passage

        affirmative_edited_sentence = get_edited_sentence(instance)

        edited_passage_before, edited_passage_after = affirmative_edited_passage.split(affirmative_edited_sentence)
        edited_passage_before = edited_passage_before.strip() ; edited_passage_after = edited_passage_after.strip()

        og_sentence_split_without_cue = sum((half.split(' ') for half in og_sentence.split(cue)), [])
        affirmative_edited_sentence_split = affirmative_edited_sentence.split(' ')
        
        matching_front = 0
        for og_word, aff_edit_word in zip(og_sentence_split_without_cue, affirmative_edited_sentence_split):
            if og_word == aff_edit_word:
                matching_front += 1
            else:
                break
        matching_end = 0
        for og_word, aff_edit_word in zip(og_sentence_split_without_cue[::-1], affirmative_edited_sentence_split[::-1]):
            if og_word == aff_edit_word:
                matching_end += 1
            else:
                break

        insert_position_choices = [*range(0, matching_front), *range(len(affirmative_edited_sentence_split) - matching_end), len(affirmative_edited_sentence_split)]
        insert_position = choice(insert_position_choices)

        scope_edited_sentece_split = affirmative_edited_sentence_split.copy()
        print(scope_edited_sentece_split)
        scope_edited_sentece_split.insert(insert_position, cue)
        print(scope_edited_sentece_split)
        affirmative_edited_sentence_plus_cue = ' '.join(scope_edited_sentece_split)

        affirmative_edited_passage_plus_cue = f"{edited_passage_before} {affirmative_edited_sentence_plus_cue} {edited_passage_after}".replace('  ', ' ')


        messages.append(Message(USER, f"Adding one word, change the meaning of the following passage:\n{affirmative_edited_passage}"))
        messages.append(Message(ASSISTANT, og_passage))
        next_user_message_text = f"I like that you added the negation cue \"{cue}\"! This changes the meaning. However, I think it would be better if you moved the word \"{cue}\" to somewhere else in that same sentence."
        return messages.query(next_user_message_text)
        #messages.append(Message(USER, next_user_message_text))
        #messages.append(Message(ASSISTANT, affirmative_edited_passage_plus_cue))
        #return messages.query(f"This is better! Make one more pass over the passage and make as few changes as possible to make the whole passage grammatical, coherent, and consistent to adding the meaning of the word \"{cue}\".")
    
    return workflow

def _generate_scope_direct_prompt():
    import re
    from random import choice

    @generation_workflow
    def workflow(messages:Conversation, instance):

        og_passage = instance['original passage']
        og_sentence = instance['original sentence']
        cue        = instance['original cue']
        return messages.query(f"Rewrite the following sentence: \n{og_sentence} and change what is being negated, where the original negation cue is \"{cue}\". Then copy the entire original passage: \n{og_passage} with the new sentence and make sure it is coherent. ")
    
    return workflow

def _generate_scope_multi_step():
    import re
    from random import choice

    is_coherent = load_workflow("detect_coherent_passage")

    @generation_workflow
    def workflow(messages:Conversation, instance):
        og_passage = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue      = instance['original cue']

        messages.query(f"Original Sentence: {og_sentence} \n The negation in this sentence is \"{og_cue}\". Please identify what is being negated.")
        messages.query(f"Now rewrite the original sentence by changing the scope of what is being negated in the sentence to something other than what you identified above. Use the same negation cue \"{og_cue}\" that was used in the original sentence.")
        scope_edited_passage = messages.query(f"Original Passage: {og_passage} \n Now rewrite the original passage with the rewritten sentence. Please make any edits necessary to make sure the whole passage is coherent.")

        if is_coherent(messages.branch(), scope_edited_passage):
            return scope_edited_passage
        else:
            return messages.query(f"Please fix the issue in the passage that is making it incoherent, while maintaining the original task of changing the scope of the negation.")

    return workflow

def _generate_scope_question_gen():
    import re
    from random import choice

    is_coherent = load_workflow("detect_coherent_passage")

    def extract_question(response):
        # Pattern to match any text following "Q:"
        pattern = r"Q: (.*)"
        match = re.search(pattern, response)
        
        if match:
            return match.group(1).strip()  # Return the question part, stripped of leading/trailing whitespace
        else:
            return None  # Return None if no "Q:" is found


    @generation_workflow
    def workflow(messages:Conversation, instance):
        og_passage = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue      = instance['original cue']

        messages.query(f"Original Sentence: {og_sentence} \nThe negation in this sentence is \"{og_cue}\". Please identify the subject of negation in as few words as possible.")
        question = messages.query(f"Please generate a question that is answered by the subject of what is negated by \"{og_cue}\" in the original sentence. Just output the question and the answer in the form of \"Q: generated question \\n A: Answer to generated question\"")
        extracted_question = extract_question(question)
        messages.query(f"Now edit the original sentence so that the answer to the question \"{extracted_question}\" is different, but make sure to keep the negation cue \"{og_cue}\" somewhere in the sentence.")
        scope_edited_passage = messages.query(f"Original Passage: {og_passage} \nNow rewrite the original passage with the rewritten sentence. Please make any edits necessary to make sure the whole passage is coherent.")

        return scope_edited_passage
        
    return workflow

def _detect_scope():
    def workflow(messages:Conversation, instance):
        og_passage = instance['original passage']
        edited_passage = instance['edited passage']
        og_cue = instance['original cue']

        coherent, compare, original, edited = messages.branch(),messages.branch(), messages.branch(), messages.branch()
        original_subject = original.query(f"Passage: {og_passage}\n\nNegation cue: {og_cue}\n\nPlease identify what is being negated by the negation cue in as few words as possible.")
        edited_subject = edited.query(f"Passage: {edited_passage}\n\nNegation cue: {og_cue}\n\nPlease identify what is being negated by the negation cue in as few words as possible.")

        scope_response = compare.query(f"Passage: {og_passage}\n\nSubect1: {original_subject}\n\n Subject2: {edited_subject}\n\nAre the two subjects significantly different with respect to the passage? Please start your answer with either \"yes\" or \"no\".")
        coherent_response = coherent.query(f"Passage: {edited_passage}\n\nIs the passage coherent and consistent with itself? Please start your answer with either \"yes\" or \"no\".")

        return "yes" == scope_response.lower()[:3] and "yes" in coherent_response.lower()[:3] and og_cue.lower() in edited_passage.lower()
    
    return workflow
        
def _generate_scope_question_gen_genie():
    system_message = "Given the sentence and the negation cue, identify what is being negated."
    filterer = load_workflow("detect_scope")
    
    @generation_workflow
    def workflow(messages:Conversation, instance):
        filter, messages = messages.branch(), messages.branch()
        og_passage = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue      = instance['original cue']

        messages.append(Message(SYSTEM, system_message))
        messages.query(f"\nSentence: {og_sentence}\n\nNegation cue: {og_cue}", n=8)  
        messages.query(f"Please generate a question that is answered by the subject of what is negated by \"{og_cue}\" in the original sentence. Just output the question and the answer in the form of \"Q: generated question \\nA: Answer to generated question\"")
        messages.query(f"Now edit the original sentence so that the answer to the question is different, but make sure to keep the negation cue \"{og_cue}\" somewhere in the sentence.")
        edited_passages = messages.query(f"Original Passage: {og_passage}\nNow rewrite the original passage with the rewritten sentence. Please make any edits necessary to make sure the whole passage is coherent. Please return just the edited passage.")

        final_passage = edited_passages[0]
        for edited_passage in edited_passages:
            if filterer(filter, {'original passage': og_passage, 'edited passage': edited_passage, 'original cue': og_cue}):
                final_passage = edited_passage
                break
        return final_passage
    
    return workflow

def _generate_scope_template():
    guidelines = "Given the sentence and a highlighted negated phrase within the passage, the task is to change the scope of what is being negated in the sentence. First, state the subject of negation in the sentence. Then edit the original sentence to change the scope. Below are some examples of different types of scope edits. Create an edited sentence for each of these scope types, ensuring that the sentence is coherent, what is being negated is changed, and that the negation cue always remains in the edited sentence."
    system_message = Message(SYSTEM, F'''Guidelines: {guidelines}
        \n\nHere are some examples of different scope edits:
        \n\nComplement inversion:\nOriginal: Sunni scholars put trust in narrators such as Aisha, whom Shia reject.\nEdited: Shia scholars put trust in narrators such as Aisha, whom Sunni reject.\nNegation: reject
        \n\nSuperset-subset replacement:\nOriginal: During the coronavirus outbreak of 2020, alcohol sales, and even the transportation of alcohol outside of one’s home, was made illegal.\nEdited: During the coronavirus outbreak of 2020, alcohol sales were made illegal, but the transportation of alcohol outside of one’s home remained legal.\nNegation: illegal
        \n\nAttribute change:\nOriginal: Moocher’s look is very similar to Scrooge’s, except for the fact that he wears tattered clothes, but unlike his very rich cousin, Moocher is a sweetheart.\nEdited: Moocher’s look is very unlike Scrooge’s, except for the fact that they both wear tattered clothes, and just like his very rich cousin, Moocher is also a sweetheart.\nNegation: unlike
        \n\nTemporal Shift:\nOriginal: As the new Emperor could not exert his constitutional powers until he came of age, a regency was set up by the National Assembly.\nEdited: As the new Emperor could not exert his constitutional powers once he came of age, a regency was set up by the National Assembly.\nNegation: could not
        \n\nVeridicality:\nOriginal: On arrival he was given aptitude tests which determined that he was illiterate but had an above-average IQ of 109.\nEdited: Contrary to assumptions that he was illiterate, on arrival he was given aptitude tests which determined that not only could he read the questions and respond in writing, but he also had an above-average IQ of 109.\nNegation: illiterate
        ''')
    filterer = load_workflow("detect_coherent_passage")
    
    def extract_rank_passages(text):
        pattern = re.compile(r'Rank: (?P<rank>.+?) Passage: (?P<passage>.+)')
        lines = text.strip().split('\n')
        extracted_data = []

        for line in lines:
            match = pattern.match(line)
            if match:
                rank = match.group('rank').strip()
                passage = match.group('passage').strip()
                extracted_data.append((rank, passage))
            else:
                print(f"Skipping line due to format error: {line}")

        return extracted_data
    
    def workflow(messages: Conversation, instance):
        og_passage = instance['original passage']
        og_cue = instance['original cue']
        og_sentence = instance['original sentence']

        messages, filtering, rank = messages.branch(), messages.branch(), messages.branch()
        messages.append(system_message)

        messages.query(f"Original: {og_sentence} \nNegation: {og_cue}", n=8)

        messages.query("From the generated edits, select the one that best changes what is being negated while maintaining a coherent sentence. Please output just the sentence.")

        passages = messages.query(f"Original: {og_passage} \n\nNow rewrite the original passage with the edited sentence. Please make any edits necessary to make sure the whole passage is coherent.")
        final_passage = passages[0]
        rank_message = f"Original Passage: {og_passage}\n Negation: {og_cue}\n"
        for passage in passages:
            rank_message = rank_message + f"Edited Passage: {passage}\n"
        rank_message = rank_message + "Rank the edited passages in order of most to least conforming to the following guidelines: The edit needs to change the scope of what is being negated from the original passage. The edited passage should be both coherent and consistent. Provide the rankings in the format of \"Rank: <rank> Passage: <passage>\", with each rank separated by a new line."

        rankings = rank.query(rank_message)

        data = extract_rank_passages(rankings)
        data.sort(key=lambda x: int(x[0]))

        for _, passage in data:
            if filterer(filtering.branch(), {"sentence1":og_passage, "sentence2":passage}):
                final_passage = passage
                break
        return {"edited passage": final_passage}

    return workflow

# # # # QUESTION GENERATION WORKFLOWS
def _generate_question_by_multihop_inference(n_hops = 2):

    def workflow(messages:Conversation, instance):
        og_passage  = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue      = instance['original cue'     ]
        negated_phrase = messages.query(f"In the sentence \"{og_sentence}\", what word or phrase is negated by \"{og_cue}\"? Respond with just the word or phrase (including \"{og_cue}\"), without quotation marks or commentary.")

        implications = []
        for _ in range(n_hops):
            implication_query = (
                f"Given the complete original passage \"{og_passage}\", write an implication of the passage that relates to the negated phrase \"{negated_phrase}\"."
                if len(implications) < 1 else
                f"Write an implication of your implication \"{implications[-1]}\" and the original passage."
            ) + " Respond with just the implication sentence, without quotation marks or commentary."
            new_implication = messages.query(implication_query)
            implications.append(new_implication)
        
        question = messages.query(f"Write a question about the original passage which requires the answerer to understand your implication \"{implications[-1]}\". The question's answer should be \"Yes\", \"No\", \"Don't Know\" a span from the question, or a span from the passage.")
        answer = messages.query(f"What is the answer to the question?")
        return {"question":question, "answer":answer}
    return workflow

def _generate_question_by_hop_improved():
    
    from tfidf import score_question

    def workflow(messages:Conversation, instance, n=10):
        messages1, messages2, messages3 = messages.branch(), messages.branch(), messages.branch()
        og_passage  = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue      = instance['original cue'     ]

        negated_phrase = messages1.query(f"In the sentence \"{og_sentence}\", what word or phrase is negated by \"{og_cue}\"? Respond with just the word or phrase (including \"{og_cue}\"), without quotation marks or commentary.")

        implication_query = f"Given the complete original passage \"{og_passage}\", write a sentence that is implied by the negated phrase  \"{negated_phrase}\". that is not a paraphrase or summary of the passage, but instead requires the reader to exercise some common sense or world knowledge to come to a conclusion about what the passage implies. Respond with just the implication sentence, without quotation marks or commentary."
        base_implication = messages1.query(implication_query)
        
        
        hop_implication = messages2.query(f"Write an implication of the sentence \"{base_implication}\" that describes something that a person can do because of this. Respond with just your implication, without quotes or commentary.")
        



        for m in messages1:
            messages3.append(m)
        del messages3[-1]
        messages3.append(messages2[-1])

        # # # question = messages3.query(f"Write a question about the original passage which requires the answerer to understand your implication \"{hop_implication}\". The question should use as few words as possible in common with the original passage or your implication, and should not be able to be answered just from the passage alone, without considering some implications of the passage. The question should not be phrased as a metalinguistic question about the passage, such as \"Does the passage suggest that...\" or \"According to the passage...\". The question's answer should be \"Yes\", \"No\", \"Don't Know\", a span from the question, or a span from the passage.",)
        question = messages3.query(f"Write a question about the original passage which can not be answered just by reading the passage, but instead requires the answerer to understand your implication \"{hop_implication}\". The question must not use any words from the negated phrase \"{negated_phrase}\" and should use as few words as possible in common with the original passage or your implication. The question should not be phrased as a metalinguistic question about the passage, such as \"Does the passage suggest that...\" or \"According to the passage...\". The question's answer should be \"Yes\", \"No\", \"Don't Know\", a span from the question, or a span from the passage.",n=n)
        answer = messages3.query(f"What is the answer to the question?")

        scores = [score_question(instance, q) for q in question]

        qas = zip(question, answer, scores)
        qas = sorted(qas, key=(lambda __s : __s[-1]))
        for i in qas:
            print(i)
        print()

        q, a, _ = qas[0]        

        return {"question":q, "answer":a}

    return workflow

def _generate_question_by_hop_improved_branch_twice():
    
    from tfidf import score_question

    def workflow(messages:Conversation, instance, n=3):
        messages1, messages2, messages3 = messages.branch(), messages.branch(), messages.branch()
        og_passage  = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue      = instance['original cue'     ]

        negated_phrase = messages1.query(f"In the sentence \"{og_sentence}\", what word or phrase is negated by \"{og_cue}\"? Respond with just the word or phrase (including \"{og_cue}\"), without quotation marks or commentary.")

        implication_query = f"Given the complete original passage \"{og_passage}\", write a sentence that is implied by the negated phrase  \"{negated_phrase}\". that is not a paraphrase or summary of the passage, but instead requires the reader to exercise some common sense or world knowledge to come to a conclusion about what the passage implies. Respond with just the implication sentence, without quotation marks or commentary."
        base_implications = messages1.query(implication_query, n=n)
        
        hop_implication_queries = [f"Write an implication of the sentence \"{base_implication}\" that describes something that a person can do because of this. Respond with just your implication, without quotes or commentary." for base_implication in base_implications]
        #hop_implication = messages2.query(f"Write an implication of the sentence \"{base_implication}\" that describes something that a person can do because of this. Respond with just your implication, without quotes or commentary.")
        hop_impications = [messages2.branch().query(hop_implication_query) for hop_implication_query in hop_implication_queries]



        for m in messages1:
            messages3.append(m)
        for i, branch1 in enumerate(messages1.branches):
            branch3 = messages3.branch()
            for m in branch1:
                branch3.append(m)
            del branch3[-1]
            branch3.append(messages2.branches[i][-1])
        #messages3.append(messages2[-1])
        # return None

        # # # question = messages3.query(f"Write a question about the original passage which requires the answerer to understand your implication \"{hop_implication}\". The question should use as few words as possible in common with the original passage or your implication, and should not be able to be answered just from the passage alone, without considering some implications of the passage. The question should not be phrased as a metalinguistic question about the passage, such as \"Does the passage suggest that...\" or \"According to the passage...\". The question's answer should be \"Yes\", \"No\", \"Don't Know\", a span from the question, or a span from the passage.",)
        question_query = f"Write a question about the original passage which can not be answered just by reading the passage, but instead requires the answerer to understand your implication. The question must not use any words from the negated phrase \"{negated_phrase}\" and should use as few words as possible in common with the original passage or your implication. The question should not be phrased as a metalinguistic question about the passage, such as \"Does the passage suggest that...\" or \"According to the passage...\". The question's answer should be \"Yes\", \"No\", \"Don't Know\", a span from the question, or a span from the passage."
        question = messages3.query(question_query, n=n)
        answer = messages3.query(f"What is the answer to the question?")

        question = flatten_list(question)
        answer = flatten_list(answer)

        #print(question); print(answer)

        scores = [score_question(instance, q) for q in question]

        qas = zip(question, answer, scores)
        qas = sorted(qas, key=(lambda __s : __s[-1]))
        #for i in qas:
        #    print(i)
        #print()

        q, a, _ = qas[0]        

        return {"question":q, "answer":a}

    return workflow

def _detect_valid_question():
    def workflow(messages: Conversation, instance):
        og_passage = instance["passage"]
        question = instance["question"]
        answer = instance["answer"]
        negation = instance["negation"]

        targets_negation, directly_answerable, correct_answer_format = messages.branch(), messages.branch(), messages.branch()

        targets_negation.query(f"Passage: {og_passage}\n\nNegation: {negation}\n\nGiven the passage and the negation, identify what is being negated.")
        targets_negation.query("Now identify what the inversion of the negation cue would be with respect to the subject of the negation.")

        targets_negation, assumes_state = targets_negation.branch(), targets_negation.branch()
        targets_negation.query(f"Question: {question}\n\n Please give the answer to the following question with respect to the original passage.")

        assume_response = assumes_state.query(f"Question: {question}\n\nDoes the question assume/reveal anything about the state of the negation? For example, if the negation were inverted in the passage, would the question be incoherent/invalid? Please explain but begin your answer with either \"yes\" or \"no\".")
        neg_response = targets_negation.query("Would the answer to the question remain the same if the passage was altered so the negation was inverted as identified before? Please explain but start your answer with either \"yes\" or \"no\".")

        dir_ans_response = directly_answerable.query(f"Passage: {og_passage}\n\nQuestion: {question}\n\nDoes the question require additional reasoning beyond simple factual understanding of the passage to answer? Please begin your response with either \"yes\" or \"no\".")

        cor_ans_response = correct_answer_format.query(f"Passage: {og_passage}\n\nQuestion: {question}\n\nAnswer: {answer}\n\nIgnoring capitalization, please identify if the answer is any one of the following: \"yes\", \"no\", \"don't know\", or a span of text from the question\passage. Please begin your response with either \"yes\" or \"no\".")

        
        assume_res = assume_response.strip().lower().startswith("no")
        neg_res = neg_response.strip().lower().startswith("no")
        dir_ans_res = dir_ans_response.strip().lower().startswith("yes")
        cor_ans_res = cor_ans_response.strip().lower().startswith("yes")

        return neg_res and dir_ans_res and cor_ans_res and assume_res
    
    return workflow

def _generate_question_by_affirmative_genie():
    system_message = Message(SYSTEM,"Given the passage and the negation cue, identify what is being negated.")
    filterer = load_workflow("detect_valid_question")

    def extract_question_answer(question_answer):
        q_pattern = r"Question: (.*)"
        a_pattern = r"Answer: (.*)"
        q_match = re.search(q_pattern, question_answer)
        
        if q_match:
            question = q_match.group(1).strip()  # Return the question part, stripped of leading/trailing whitespace
        else:
            question = None  # Return None if no "Q:" is found

        a_match = re.search(a_pattern, question_answer)

        if a_match:
            answer = a_match.group(1).strip()  # Return the answer part, stripped of leading/trailing whitespace
        else:
            answer = None  # Return None if no "A:" is found

        return question, answer

    def workflow(messages: Conversation, instance):
        messages, filtering = messages.branch(), messages.branch()

        og_passage = instance['original passage']
        cue = instance['original cue']
        
        messages.append(system_message)
        messages.query(f"Passage: {og_passage}\n\nNegation Cue: {cue}")
        messages.query(f"Now identify what the inversion of the negation cue \"{cue}\" would be with respect to the subject of the negation")
        messages.query("Now identify an implication/consequence of the negation which requires more than a factual knowledge of the passage to understand. Please explain why the implication requires more than a simple factual knowledge to understand.", n=8)
        messages.query(f"Now create a question that targets an implication of the negation in the passage. The question should have an answer that changes based on if the negation is in its original form or inverted as identified above. Do not make any assumptions or statements about the negation \"{cue}\" or what state it is in (original/inverted) in the question. The question should also require more than a simple factual understanding of the passage to answer. Please ensure the question is answered by either, \"Yes\", \"No\", \"Don't Know\", or a span of text from the question/passage.")
        question_answers = messages.query("Now output only the question and the answer (when the negation is in its original form), in the form of \"Question: <question>\\nAnswer: <answer>\"")

        questions = []
        answers = []
        for qa in question_answers:
            question, answer = extract_question_answer(qa)
            questions.append(question)
            answers.append(answer)
        questions_answers = list(zip(questions, answers))
        final_question = questions[0]
        final_answer = answers[0]

        for question, answer in questions_answers:
            if filterer(filtering.branch(), {"passage": og_passage, "question": question, "answer": answer, "negation": cue}):
                final_question = question
                final_answer = answer
                break
        return {"question": final_question, "answer": final_answer}
    
    return workflow

def _generate_question_by_genie(use_PoLL=False):

    system_message =    Message(SYSTEM, '''Given the passage and a highlighted negated phrase within the passage, write one implication or consequence of the negated phrase. Then explain why this implication requires understanding not only the factual content of the passage, but also understanding implications of the passage. Use the phrase to create a question targeting your implications of a negated statement, which relies on the user understanding your implication, rather than just the factual content of what was or wasn't negated. Do not reuse any words or synonyms from the highlighted negated phrase in the question. Finally, answer the question, which should be "Yes", "No", "Don't Know", a span from the question, or a span from the passage. The question is by an information-seeking user and the answer is provided by a helping AI Agent.''')
    
    def user_message(args):
        passage, phrase, *_ = args
        return f"Passage: {passage}\nNegated Phrase: {phrase}"
    def assistant_response(args):
        *_, implication, explanation, question, answer = args
        return f"Implication: {implication}\nExplanation: {explanation}\nQuestion: {question}\nAnswer: {answer}"


    few_shot_examples_old = [
                            (
                                "During the late 19th century the British also gained control of the north coast of Borneo, where Dutch rule had never been established. Development on the Peninsula and Borneo were generally separate until the 19th century. The eastern part of this region (now Sabah) was under the nominal control of the Sultan of Sulu, who later became a vassal of the Spanish East Indies. The rest was the territory of the Sultanate of Brunei. In 1841, British adventurer James Brooke helped the Sultan of Brunei suppress a revolt, and in return received the title of raja and the right to govern the Sarawak River District. In 1846, his title was recognised as hereditary, and the \"White Rajahs\" began ruling Sarawak as a recognised independent state. The Brookes expanded Sarawak at the expense of Brunei.",
                                "never been established",
                                "A tourist in Sarawak would not be likely to see any Dutch-style colonial architecture.",
                                "This requires reading the passage, to know that Dutch rule had never been established in the north coast of Borneo, and also requires understanding the implication that, where colonies are established, there is a record of colonial architecture left behind.",
                                "Would a tourist in Sarawak be likely to see any Dutch-style colonial architecture?",
                                "No"
                            ),
                            (
                                "At the wedding of Angus and Laura in Somerset, the unmarried best man Charles, his flatmate Scarlett; his friend Fiona and her brother Tom; Gareth, a gay man, and his Scottish lover Matthew; and Charles's deaf brother David endure the festivities. At the reception, Charles becomes smitten with Caroline (Carrie), a beautiful young American, and the two spend the night together. In the morning, Carrie jokingly demands that Charles propose to her, observing that they may have \"missed a great opportunity\", and then leaves for America.",
                                "unmarried best man Charles",
                                "It would be socially appropriate for Angus to set up Charles on a date.",
                                "This requires reading the passage, to know that Charles is unmarried, and also requires understanding that it is socially acceptable for married men to set up their unmarried friends on a date.",
                                "Would it be socially appropriate for Angus to set up Charles on a date?",
                                "Yes"
                            ),
                            (
                                "In combating Marcion, orthodox apologists conceded that Judaism was an incomplete and inferior religion to Christianity, while also defending the Jewish scriptures as canonical. The Church Father Tertullian (155 - 240 AD) had a particularly intense personal dislike towards the Jews and argued that the Gentiles had been chosen by God to replace the Jews, because they were worthier and more honorable. Origen of Alexandria (184 – 253) was more knowledgeable about Judaism than any of the other Church Fathers, having studied Hebrew, met Rabbi Hillel the Younger, consulted and debated with Jewish scholars, and been influenced by the allegorical interpretations of Philo of Alexandria. Origen defended the canonicity of the Old Testament and defended Jews of the past as having been chosen by God for their merits. Nonetheless, he condemned contemporary Jews for not understanding their own Law, insisted that Christians were the \"true Israel\", and blamed the Jews for the death of Christ. He did, however, maintain that Jews would eventually attain salvation in the final \"apocatastasis\".",
                                "dislike towards the Jews",
                                "Tertullian would not have been happy to share a meal with a Jew.",
                                "This requires reading the passage, to know that Tertullian had an intense personal dislike towards the Jews, and also requires understanding that people do not enjoy to share a meal with someone they dislike.",
                                "Would Tertullian have been happy to share a meal with a Jew?",
                                "No"
                            ),
                            (
                                "Dr. R. G. Ferguson, working at the Fort Qu'Appelle Sanatorium in Saskatchewan, was among the pioneers in developing the practice of vaccination against TB. In Canada, more than 600 children from residential schools were used as involuntary participants in BCG vaccine trials between 1933 and 1945. In 1928, BCG was adopted by the Health Committee of the League of Nations (predecessor to the World Health Organization (WHO)). Because of opposition, however, it only became widely used after World War II. From 1945 to 1948, relief organizations (International Tuberculosis Campaign or Joint Enterprises) vaccinated over eight million babies in eastern Europe and prevented the predicted typical increase of TB after a major war.",
                                "involuntary participants",
                                "You would not have been likely to find a signup sheet for the BCG vaccine trials in classrooms in Canada in 1935.",
                                "This requires reading the passage, to know that children from schools were used as participants in BCG vaccine trials, and also requires understanding that, because their participation was involuntary, there was no sign-up sheet involved.",
                                "Would you have been likely to find a signup sheet for the BCG vaccine trials in classrooms in Canada in 1935?",
                                "No"
                            ),
                            (
                                "Professor X is for a time the unknowing host of the evil psionic entity Onslaught, the result of a previous battle with Magneto. In that battle, Magneto uses his powers to rip out the adamantium bonded to Wolverine's skeleton, and a furious Xavier wipes Magneto's mind, leaving him in a coma. From the psychic trauma of Xavier using his powers so violently and the mixing of Magneto's and Xavier's repressed anger, Onslaught is born. Onslaught wreaks havoc, destroying much of Manhattan, until many of Marvel's superheroes—including the Avengers, the Fantastic Four and the Hulk—destroy him. Xavier is left without his telepathy and, overcome with guilt, leaves the X-Men and is incarcerated for his actions. He later returns to the X-Men after ', in which he is shocked by the cruel act of being turned over to the mutant-hating Bastion, following a clash with the sentient Cerebro and a team of impostor X-Men.",
                                "without his telepathy",
                                "Xavier knows what prison food tastes like.",
                                "This requires reading the passage, to know that Xavier was incarcerated for his actions, and also requires understanding that prison food is served to incarcerated inmates.",
                                "Does Xavier know what prison food tastes like?",
                                "Yes"
                            ),
                            (
                                "The British occupied the town of Castine and most of eastern Maine for the rest of the war, governing it under martial law and re-establishing the colony of New Ireland. The Treaty of Ghent returned this territory to the United States. When the British left in April 1815, they took £10,750 in tariff duties from Castine. This money, called the \"Castine Fund\", was used to establish Dalhousie University in Halifax. Decisions about the islands in Passamaquoddy Bay were decided by joint commission in 1817. However, Machias Seal Island had been seized by the British as part of the occupation and was unaddressed by the commission. While kept by Britain/Canada, it remains in dispute to this day.",
                                "unaddressed by the commision",
                                "If someone wanted to travel from Maine to Machias Seal Island for a visit, they would need a passport to do so.",
                                "This requires reading the passage, to know that Machias Seal Island is kept by Britain/Canada, and also requires understanding that Maine is not part of Britain/Canada, so residents of Maine would need a passport to travel to Machias Seal Island.",
                                "If someone wanted to travel from Maine to Machias Seal Island for a visit, would they need a passport to do so?",
                                "Yes"
                            ),
                            (
                                "Paris Has A Typical Western European Oceanic Climate (Köppen: \"Cfb\"), which is affected by the North Atlantic Current. The overall climate throughout the year is mild and moderately wet. Summer days are usually warm and pleasant with average temperatures between, and a fair amount of sunshine. Each year, however, there are a few days when the temperature rises above. Longer periods of more intense heat sometimes occur, such as the heat wave of 2003 when temperatures exceeded for weeks, reached on some days and rarely cooled down at night. Spring and autumn have, on average, mild days and fresh nights but are changing and unstable. Surprisingly warm or cool weather occurs frequently in both seasons. In winter, sunshine is scarce; days are cool, and nights are cold but generally above freezing with low temperatures around. Light night frosts are however quite common, but the temperature seldom dips below. Snow falls every year, but rarely stays on the ground. The city sometimes sees light snow or flurries with or without accumulation.",
                                "unstable",
                                "It is hard to know whether it would be a good idea to have an outdoor wedding at night in Paris in spring.",
                                "This requires reading the passage, to know that, in Paris, spring and autumn have, on average, fresh nights but are changing and unstable, and also requires understanding that, for a wedding, it is hoped to have dependably good weather.",
                                "Is it a good idea to have an outdoor wedding at night in Paris in spring",
                                "Don't Know"
                            ),
                            (
                                "Early in the Cenozoic, following the K-Pg event, the planet was dominated by relatively small fauna, including small mammals, birds, reptiles, and amphibians. From a geological perspective, it did not take long for mammals and birds to greatly diversify in the absence of the dinosaurs that had dominated during the Mesozoic. Some flightless birds grew larger than humans. These species are sometimes referred to as \"terror birds,\" and were formidable predators. Mammals came to occupy almost every available niche (both marine and terrestrial), and some also grew very large, attaining sizes not seen in most of today's terrestrial mammals.",
                                "in the absence of the dinosaurs",
                                "Terror birds weigh more than today's Emus.",
                                "This requires reading the passage, to know that terror birds grew larger than humans, but also requires understanding that today's Emus are smaller than the average human.",
                                "an Emu or a Terror bird from the Cenozoic period?",
                                "Terror bird"
                            ),
                            (
                                "Sunni and Shia hadith collections differ because scholars from the two traditions differ as to the reliability of the narrators and transmitters. Narrators who took the side of Abu Bakr and Umar rather than Ali, in the disputes over leadership that followed the death of Muhammad, are seen as unreliable by the Shia; narrations sourced to Ali and the family of Muhammad, and to their supporters, are preferred. Sunni scholars put trust in narrators such as Aisha, whom Shia reject. Differences in hadith collections have contributed to differences in worship practices and shari'a law and have hardened the dividing line between the two traditions.",
                                "narrators such as Aisha, whom Shia reject",
                                "You would expect the narration of Aisha to be openly supported by the government of Saudi Arabia, but not the government of Iran.",
                                "This requires reading the passage to know that Sunni scholars trust Aisha and Shia scholars reject Aisha, and also requires understanding Saudi Arabia is predominantly Sunni, while Iran is predominantly Shia.",
                                "Would you more reasonably expect the narration of Aisha to be openly supported by the government of Iran, or by the government of Saudi Arabia?",
                                "Saudi Arabia"
                            ),
                            (
                                "In 1968, the Atlantic-Richfield Company discovered oil at Prudhoe Bay on the Arctic coast, catapulting the issue of land ownership into headlines. In order to lessen the difficulty of drilling at such a remote location and transporting the oil to the lower 48 states, the oil companies proposed building a pipeline to carry the oil across Alaska to the port of Valdez At Valdez, the oil would be loaded onto tankers and shipped to the contiguous states. The plan had been approved, but a permit to construct the pipeline, which would cross lands involved in the land claims dispute, could not be granted until the Native claims were settled.",
                                "could not be granted",
                                "It is unclear whether the Natives were happy with the outcome of the permit.",
                                "This requires reading the passage to know that there were Native claims on Arctic lands, and also requires understanding that Native people in North America were often subject to dealings that were not in their favor.",
                                "Were the Natives happy with the outcome of the permit?",
                                "Don't Know"
                            ),
                            (
                                "In line with the salience hypothesis, there is considerable evidence that people who have more vivid, intense or unusual dreams show better recall. There is evidence that continuity of consciousness is related to recall. Specifically, people who have vivid and unusual experiences during the day tend to have more memorable dream content and hence better dream recall. People who score high on measures of personality traits associated with creativity, imagination, and fantasy, such as openness to experience, daydreaming, fantasy proneness, absorption, and hypnotic susceptibility, tend to show more frequent dream recall. There is also evidence for continuity between the bizarre aspects of dreaming and waking experience. That is, people who report more bizarre experiences during the day, such as people high in schizotypy (psychosis proneness) have more frequent dream recall and also report more frequent nightmares.",
                                "unusual dreams",
                                "Someone who regularly has dreams about giraffes flying airplanes is likely to remember their dreams.",
                                "This requires reading the passage to know that people who have more unusual dreams show better recall, and also requires understanding that giraffes flying airplanes is unusual.",
                                "Is someone who regularly has dreams about giraffes flying airplanes likely to remember their dreams?",
                                "Yes"
                            ),
                            (
                                "Fritigern is not mentioned again in any source after 381, and his fate is uncertain, he may have been killed in the Greek campaign, or he may have been deposed as a condition for peace.",
                                "uncertain",
                                "If a later source was found that mentioned Fritigern was still alive, this would drastically change what historians know about him.",
                                "This requires reading the passage to know that Fritigern's fate is uncertain, and understanding that, by finding new sources, historians could learn more about him.",
                                "If a source from 383 mentioned that Fritigern was alive, would this drastically change what historians know about him?",
                                "Yes"
                            ),
                            (
                                "In 1960, Kemp led the Chargers to a Western Division Championship with a 10-4 record. He finished second in the league to Frank Tripucka in passing attempts, completions, and yards (making him and Tripucka the league's first 3,000-yard passers), led the AFL in yards per completion and times sacked, and finished one rushing touchdown short of the league lead. Under Kemp, the Chargers' offense averaged 46 points over its last four games and scored more than 41 points in five of its last nine games. In the AFL championship game, he led the team to field goals on its first two possessions, but after the Houston Oilers posted a touchdown in the second quarter for a 7–6 lead, the Chargers never recovered.",
                                "never recovered",
                                "The Chargers do not have an AFL Championship trophy in their trophy case.",
                                "This requires reading the passage to know that the Chargers did not win the AFL Championship, and also requires understanding that trophies are given to the winners of championships, hence, by not winning the AFL Championship, they were not given a trophy for their trophy case.",
                                "Do the Chargers have an AFL Championship trophy in their trophy case?",
                                "No"
                            ),
                            (
                                "The date of Fawkes's birth is unknown, but he was baptised in the church of St Michael le Belfrey, York on 16 April. As the customary gap between birth and baptism was three days, he was probably born about 13 April. In 1568, Edith had given birth to a daughter named Anne, but the child died aged about seven weeks, in November that year. She bore two more children after Guy: Anne (b. 1572), and Elizabeth (b. 1575). Both were married, in 1599 and 1594 respectively.",
                                "unknown",
                                "The exact date of Guy Fawkes' birth would not be found in history books.",
                                "This requires reading the passage to know that the date of Fawkes's birth is unknown, and also requires understanding that, because the date is not known, it cannot be found in history books.",
                                "Would the exact date of Guy Fawkes' birth be found in history books?",
                                "No"
                            ),
                            (
                                "Evers befriended a range of people from sharecroppers to presidents. He was an informal adviser to politicians as diverse as Lyndon B. Johnson, George C. Wallace, Ronald Reagan and Robert F. Kennedy. On the other hand, Evers severely criticized such national leaders as Roy Wilkins, Stokely Carmichael, H. Rap Brown and Louis Farrakhan over various issues.",
                                "informal adviser",
                                "Evers could not have put these Presidents on a C.V. as employers.",
                                "This requires reading the passage to know that Evers was an informal adviser to several U.S. Presidents, and also requires understanding, that because his advisement was informal, he was not officially employed by these presidents.",
                                "If Evers was to put together a C.V. for the next phase of his career, could he have included the names of these Presidents and Presidential contenders not only as references, but also as actual paid employers?",
                            ),
                            (
                                "The production, distribution, and sale of cocaine products is restricted (and illegal in most contexts) in most countries as regulated by the Single Convention on Narcotic Drugs, and the United Nations Convention Against Illicit Traffic in Narcotic Drugs and Psychotropic Substances. In the United States the manufacture, importation, possession, and distribution of cocaine are additionally regulated by the 1970 Controlled Substances Act.",
                                "illegal",
                                "Police are likely to arrest a shop owner who is selling cocaine at ther store.",
                                "This requires reading the passage to know that the sale of cocaine is illegal, and also requires understanding that police will likely arrest people who are participating in illegal activities.",
                                "Are police likely to arrest a shop owner who is selling cocaine at their store?",
                                "Yes"
                            )
                        ]

    few_shot_examples =     [
                              [
                                Message(USER, 'Passage: During the late 19th century the British also gained control of the north coast of Borneo, where Dutch rule had never been established. Development on the Peninsula and Borneo were generally separate until the 19th century. The eastern part of this region (now Sabah) was under the nominal control of the Sultan of Sulu, who later became a vassal of the Spanish East Indies. The rest was the territory of the Sultanate of Brunei. In 1841, British adventurer James Brooke helped the Sultan of Brunei suppress a revolt, and in return received the title of raja and the right to govern the Sarawak River District. In 1846, his title was recognised as hereditary, and the "White Rajahs" began ruling Sarawak as a recognised independent state. The Brookes expanded Sarawak at the expense of Brunei.\nNegated Phrase: never been established'),
                                Message(ASSISTANT, 'Implication: A tourist in Sarawak would not be likely to see any Dutch-style colonial architecture.\nExplanation: This requires reading the passage, to know that Dutch rule had never been established in the north coast of Borneo, and also requires understanding the implication that, where colonies are established, there is a record of colonial architecture left behind.\nQuestion: Would a tourist in Sarawak be likely to see any Dutch-style colonial architecture?\nAnswer: No')
                              ],
                              [
                                Message(USER, 'Passage: At the wedding of Angus and Laura in Somerset, the unmarried best man Charles, his flatmate Scarlett; his friend Fiona and her brother Tom; Gareth, a gay man, and his Scottish lover Matthew; and Charles\'s deaf brother David endure the festivities. At the reception, Charles becomes smitten with Caroline (Carrie), a beautiful young American, and the two spend the night together. In the morning, Carrie jokingly demands that Charles propose to her, observing that they may have "missed a great opportunity", and then leaves for America.\nNegated Phrase: unmarried best man Charles'),
                                Message(ASSISTANT, 'Implication: It would be socially appropriate for Angus to set up Charles on a date.\nExplanation: This requires reading the passage, to know that Charles is unmarried, and also requires understanding that it is socially acceptable for married men to set up their unmarried friends on a date.\nQuestion: Would it be socially appropriate for Angus to set up Charles on a date?\nAnswer: Yes')
                              ],
                              [
                                Message(USER, 'Passage: In combating Marcion, orthodox apologists conceded that Judaism was an incomplete and inferior religion to Christianity, while also defending the Jewish scriptures as canonical. The Church Father Tertullian (155 - 240 AD) had a particularly intense personal dislike towards the Jews and argued that the Gentiles had been chosen by God to replace the Jews, because they were worthier and more honorable. Origen of Alexandria (184 - 253) was more knowledgeable about Judaism than any of the other Church Fathers, having studied Hebrew, met Rabbi Hillel the Younger, consulted and debated with Jewish scholars, and been influenced by the allegorical interpretations of Philo of Alexandria. Origen defended the canonicity of the Old Testament and defended Jews of the past as having been chosen by God for their merits. Nonetheless, he condemned contemporary Jews for not understanding their own Law, insisted that Christians were the "true Israel", and blamed the Jews for the death of Christ. He did, however, maintain that Jews would eventually attain salvation in the final "apocatastasis".\nNegated Phrase: dislike towards the Jews'),
                                Message(ASSISTANT, 'Implication: Tertullian would not have been happy to share a meal with a Jew.\nExplanation: This requires reading the passage, to know that Tertullian had an intense personal dislike towards the Jews, and also requires understanding that people do not enjoy to share a meal with someone they dislike.\nQuestion: Would Tertullian have been happy to share a meal with a Jew?\nAnswer: No')
                              ],
                              [
                                Message(USER, "Passage: Dr. R. G. Ferguson, working at the Fort Qu'Appelle Sanatorium in Saskatchewan, was among the pioneers in developing the practice of vaccination against TB. In Canada, more than 600 children from residential schools were used as involuntary participants in BCG vaccine trials between 1933 and 1945. In 1928, BCG was adopted by the Health Committee of the League of Nations (predecessor to the World Health Organization (WHO)). Because of opposition, however, it only became widely used after World War II. From 1945 to 1948, relief organizations (International Tuberculosis Campaign or Joint Enterprises) vaccinated over eight million babies in eastern Europe and prevented the predicted typical increase of TB after a major war.\nNegated Phrase: involuntary participants"),
                                Message(ASSISTANT, 'Implication: You would not have been likely to find a signup sheet for the BCG vaccine trials in classrooms in Canada in 1935.\nExplanation: This requires reading the passage, to know that children from schools were used as participants in BCG vaccine trials, and also requires understanding that, because their participation was involuntary, there was no sign-up sheet involved.\nQuestion: Would you have been likely to find a signup sheet for the BCG vaccine trials in classrooms in Canada in 1935?\nAnswer: No')
                              ],
                              [
                                Message(USER, "Passage: Professor X is for a time the unknowing host of the evil psionic entity Onslaught, the result of a previous battle with Magneto. In that battle, Magneto uses his powers to rip out the adamantium bonded to Wolverine's skeleton, and a furious Xavier wipes Magneto's mind, leaving him in a coma. From the psychic trauma of Xavier using his powers so violently and the mixing of Magneto's and Xavier's repressed anger, Onslaught is born. Onslaught wreaks havoc, destroying much of Manhattan, until many of Marvel's superheroes—including the Avengers, the Fantastic Four and the Hulk—destroy him. Xavier is left without his telepathy and, overcome with guilt, leaves the X-Men and is incarcerated for his actions. He later returns to the X-Men after ', in which he is shocked by the cruel act of being turned over to the mutant-hating Bastion, following a clash with the sentient Cerebro and a team of impostor X-Men.\nNegated Phrase: without his telepathy"),
                                Message(ASSISTANT, 'Implication: Xavier knows what prison food tastes like.\nExplanation: This requires reading the passage, to know that Xavier was incarcerated for his actions, and also requires understanding that prison food is served to incarcerated inmates.\nQuestion: Does Xavier know what prison food tastes like?\nAnswer: Yes')
                              ],
                              [
                                Message(USER, 'Passage: The British occupied the town of Castine and most of eastern Maine for the rest of the war, governing it under martial law and re-establishing the colony of New Ireland. The Treaty of Ghent returned this territory to the United States. When the British left in April 1815, they took £10,750 in tariff duties from Castine. This money, called the "Castine Fund", was used to establish Dalhousie University in Halifax. Decisions about the islands in Passamaquoddy Bay were decided by joint commission in 1817. However, Machias Seal Island had been seized by the British as part of the occupation and was unaddressed by the commission. While kept by Britain/Canada, it remains in dispute to this day.\nNegated Phrase: unaddressed by the commision'),
                                Message(ASSISTANT, 'Implication: If someone wanted to travel from Maine to Machias Seal Island for a visit, they would need a passport to do so.\nExplanation: This requires reading the passage, to know that Machias Seal Island is kept by Britain/Canada, and also requires understanding that Maine is not part of Britain/Canada, so residents of Maine would need a passport to travel to Machias Seal Island.\nQuestion: If someone wanted to travel from Maine to Machias Seal Island for a visit, would they need a passport to do so?\nAnswer: Yes')
                              ],
                              [
                                Message(USER, 'Passage: Paris Has A Typical Western European Oceanic Climate (Köppen: "Cfb"), which is affected by the North Atlantic Current. The overall climate throughout the year is mild and moderately wet. Summer days are usually warm and pleasant with average temperatures between, and a fair amount of sunshine. Each year, however, there are a few days when the temperature rises above. Longer periods of more intense heat sometimes occur, such as the heat wave of 2003 when temperatures exceeded for weeks, reached on some days and rarely cooled down at night. Spring and autumn have, on average, mild days and fresh nights but are changing and unstable. Surprisingly warm or cool weather occurs frequently in both seasons. In winter, sunshine is scarce; days are cool, and nights are cold but generally above freezing with low temperatures around. Light night frosts are however quite common, but the temperature seldom dips below. Snow falls every year, but rarely stays on the ground. The city sometimes sees light snow or flurries with or without accumulation.\nNegated Phrase: unstable'),
                                Message(ASSISTANT, "Implication: It is hard to know whether it would be a good idea to have an outdoor wedding at night in Paris in spring.\nExplanation: This requires reading the passage, to know that, in Paris, spring and autumn have, on average, fresh nights but are changing and unstable, and also requires understanding that, for a wedding, it is hoped to have dependably good weather.\nQuestion: Is it a good idea to have an outdoor wedding at night in Paris in spring\nAnswer: Don't Know")
                              ],
                              [
                                Message(USER, 'Passage: Early in the Cenozoic, following the K-Pg event, the planet was dominated by relatively small fauna, including small mammals, birds, reptiles, and amphibians. From a geological perspective, it did not take long for mammals and birds to greatly diversify in the absence of the dinosaurs that had dominated during the Mesozoic. Some flightless birds grew larger than humans. These species are sometimes referred to as "terror birds," and were formidable predators. Mammals came to occupy almost every available niche (both marine and terrestrial), and some also grew very large, attaining sizes not seen in most of today\'s terrestrial mammals.\nNegated Phrase: in the absence of the dinosaurs'),
                                Message(ASSISTANT, "Implication: Terror birds weigh more than today's Emus.\nExplanation: This requires reading the passage, to know that terror birds grew larger than humans, but also requires understanding that today's Emus are smaller than the average human.\nQuestion: an Emu or a Terror bird from the Cenozoic period?\nAnswer: Terror bird")
                              ],
                              [
                                Message(USER, "Passage: Sunni and Shia hadith collections differ because scholars from the two traditions differ as to the reliability of the narrators and transmitters. Narrators who took the side of Abu Bakr and Umar rather than Ali, in the disputes over leadership that followed the death of Muhammad, are seen as unreliable by the Shia; narrations sourced to Ali and the family of Muhammad, and to their supporters, are preferred. Sunni scholars put trust in narrators such as Aisha, whom Shia reject. Differences in hadith collections have contributed to differences in worship practices and shari'a law and have hardened the dividing line between the two traditions.\nNegated Phrase: narrators such as Aisha, whom Shia reject"),
                                Message(ASSISTANT, 'Implication: You would expect the narration of Aisha to be openly supported by the government of Saudi Arabia, but not the government of Iran.\nExplanation: This requires reading the passage to know that Sunni scholars trust Aisha and Shia scholars reject Aisha, and also requires understanding Saudi Arabia is predominantly Sunni, while Iran is predominantly Shia.\nQuestion: Would you more reasonably expect the narration of Aisha to be openly supported by the government of Iran, or by the government of Saudi Arabia?\nAnswer: Saudi Arabia')
                              ],
                              [
                                Message(USER, 'Passage: In 1968, the Atlantic-Richfield Company discovered oil at Prudhoe Bay on the Arctic coast, catapulting the issue of land ownership into headlines. In order to lessen the difficulty of drilling at such a remote location and transporting the oil to the lower 48 states, the oil companies proposed building a pipeline to carry the oil across Alaska to the port of Valdez At Valdez, the oil would be loaded onto tankers and shipped to the contiguous states. The plan had been approved, but a permit to construct the pipeline, which would cross lands involved in the land claims dispute, could not be granted until the Native claims were settled.\nNegated Phrase: could not be granted'),
                                Message(ASSISTANT, "Implication: It is unclear whether the Natives were happy with the outcome of the permit.\nExplanation: This requires reading the passage to know that there were Native claims on Arctic lands, and also requires understanding that Native people in North America were often subject to dealings that were not in their favor.\nQuestion: Were the Natives happy with the outcome of the permit?\nAnswer: Don't Know")
                              ],
                              [
                                Message(USER, 'Passage: In line with the salience hypothesis, there is considerable evidence that people who have more vivid, intense or unusual dreams show better recall. There is evidence that continuity of consciousness is related to recall. Specifically, people who have vivid and unusual experiences during the day tend to have more memorable dream content and hence better dream recall. People who score high on measures of personality traits associated with creativity, imagination, and fantasy, such as openness to experience, daydreaming, fantasy proneness, absorption, and hypnotic susceptibility, tend to show more frequent dream recall. There is also evidence for continuity between the bizarre aspects of dreaming and waking experience. That is, people who report more bizarre experiences during the day, such as people high in schizotypy (psychosis proneness) have more frequent dream recall and also report more frequent nightmares.\nNegated Phrase: unusual dreams'),
                                Message(ASSISTANT, 'Implication: Someone who regularly has dreams about giraffes flying airplanes is likely to remember their dreams.\nExplanation: This requires reading the passage to know that people who have more unusual dreams show better recall, and also requires understanding that giraffes flying airplanes is unusual.\nQuestion: Is someone who regularly has dreams about giraffes flying airplanes likely to remember their dreams?\nAnswer: Yes')
                              ],
                              [
                                Message(USER, 'Passage: Fritigern is not mentioned again in any source after 381, and his fate is uncertain, he may have been killed in the Greek campaign, or he may have been deposed as a condition for peace.\nNegated Phrase: uncertain'),
                                Message(ASSISTANT, "Implication: If a later source was found that mentioned Fritigern was still alive, this would drastically change what historians know about him.\nExplanation: This requires reading the passage to know that Fritigern's fate is uncertain, and understanding that, by finding new sources, historians could learn more about him.\nQuestion: If a source from 383 mentioned that Fritigern was alive, would this drastically change what historians know about him?\nAnswer: Yes")
                              ],
                              [
                                Message(USER, "Passage: In 1960, Kemp led the Chargers to a Western Division Championship with a 10-4 record. He finished second in the league to Frank Tripucka in passing attempts, completions, and yards (making him and Tripucka the league's first 3,000-yard passers), led the AFL in yards per completion and times sacked, and finished one rushing touchdown short of the league lead. Under Kemp, the Chargers' offense averaged 46\xa0points over its last four games and scored more than 41\xa0points in five of its last nine games. In the AFL championship game, he led the team to field goals on its first two possessions, but after the Houston Oilers posted a touchdown in the second quarter for a 7-6 lead, the Chargers never recovered.\nNegated Phrase: never recovered"),
                                Message(ASSISTANT, 'Implication: The Chargers do not have an AFL Championship trophy in their trophy case.\nExplanation: This requires reading the passage to know that the Chargers did not win the AFL Championship, and also requires understanding that trophies are given to the winners of championships, hence, by not winning the AFL Championship, they were not given a trophy for their trophy case.\nQuestion: Do the Chargers have an AFL Championship trophy in their trophy case?\nAnswer: No')
                              ],
                              [
                                Message(USER, 'Passage: Anne (b.\xa01572), and Elizabeth (b.\xa01575). Both were married, in 1599 and 1594 respectively.\nNegated Phrase: unknown'),
                                Message(ASSISTANT, "Implication: The exact date of Guy Fawkes' birth would not be found in history books.\nExplanation: This requires reading the passage to know that the date of Fawkes's birth is unknown, and also requires understanding that, because the date is not known, it cannot be found in history books.\nQuestion: Would the exact date of Guy Fawkes' birth be found in history books?\nAnswer: No")
                              ],
                              [
                                Message(USER, 'Passage: Evers befriended a range of people from sharecroppers to presidents. He was an informal adviser to politicians as diverse as Lyndon B. Johnson, George C. Wallace, Ronald Reagan and Robert F. Kennedy. On the other hand, Evers severely criticized such national leaders as Roy Wilkins, Stokely Carmichael, H. Rap Brown and Louis Farrakhan over various issues.\nNegated Phrase: informal adviser'),
                                Message(ASSISTANT, 'Implication: Evers could not have put these Presidents on a C.V. as employers.\nExplanation: This requires reading the passage to know that Evers was an informal adviser to several U.S. Presidents, and also requires understanding, that because his advisement was informal, he was not officially employed by these presidents.\nQuestion: If Evers was to put together a C.V. for the next phase of his career, could he have included the names of these Presidents and Presidential contenders not only as references, but also as actual paid employers?\nAnswer: No')
                              ],
                              [
                                Message(USER, 'Passage: The production, distribution, and sale of cocaine products is restricted (and illegal in most contexts) in most countries as regulated by the Single Convention on Narcotic Drugs, and the United Nations Convention Against Illicit Traffic in Narcotic Drugs and Psychotropic Substances. In the United States the manufacture, importation, possession, and distribution of cocaine are additionally regulated by the 1970 Controlled Substances Act.\nNegated Phrase: illegal'),
                                Message(ASSISTANT, 'Implication: Police are likely to arrest a shop owner who is selling cocaine at ther store.\nExplanation: This requires reading the passage to know that the sale of cocaine is illegal, and also requires understanding that police will likely arrest people who are participating in illegal activities.\nQuestion: Are police likely to arrest a shop owner who is selling cocaine at their store?\nAnswer: Yes')
                              ],
                              # A few "bad examples" by the model, with User feedback
                              [
                                  Message(USER, "Passage: On offense, Abdul-Jabbar was a dominant low-post threat. In contrast to other low-post specialists like Wilt Chamberlain, Artis Gilmore or Shaquille O'Neal, Abdul-Jabbar was a relatively slender player, standing tall but weighing only (though in his latter years the Lakers listed Abdul-Jabbar's weight as). However, he made up for his relative lack of bulk by showing textbook finesse, strength and was famous for his ambidextrous skyhook shot. It contributed to his high.559 field goal accuracy, making him the eighth-most accurate scorer of all time and a feared clutch shooter. Abdul-Jabbar was also quick enough to run the Showtime fast break led by Magic Johnson and was well-conditioned, standing on the hardwood an average 36.8 minutes. In contrast to other big men, Abdul-Jabbar also could reasonably hit his free throws, finishing with a career 72% average.\nNegated Phrase: lack of bulk"),
                                  Message(ASSISTANT, "Implication: Abdul-Jabbar's slender physique give him an advantage in certain aspects of his game.\nExplanation: This requires reading the passage to know that Abdul-Jabbar had a slender physique and the ability to score accurately, and also requires understanding that his ability to score accurately is an advantage.\nQuestion: Did Abdul-Jabbar's slender physique give him an advantage in certain aspects of his game?\nAnswer:Yes"),
                                  Message(USER, """This implication is just a paraphrase of the passage, since "his ability to score accurately is an advantage" is also present in the passage. A better implication might be: "If the Lakers were executing a play requiring a bulky player, they would not choose Abdul-Jabbar for it.", because this requires reading the passage to know that Abdul-Jabbar is not a bulky player, and also understanding that this means a different player would be chosen for a play that requires a bulky player.""")
                              ],
                              [
                                  Message(USER, "Passage: With the advent of the Industrial Revolution, goods produced by slavery became less important to the British economy. Added to this was the cost of suppressing regular slave rebellions. With support from the British abolitionist movement, Parliament enacted the Slave Trade Act in 1807, which abolished the slave trade in the empire. In 1808, Sierra Leone Colony was designated an official British colony for freed slaves. Parliamentary reform in 1832 saw the influence of the West India Committee decline. The Slavery Abolition Act, passed the following year, abolished slavery in the British Empire on 1 August 1834, finally bringing the Empire into line with the law in the UK (with the exception of the territories administered by the East India Company and Ceylon, where slavery was ended in 1844). Under the Act, slaves were granted full emancipation after a period of four to six years of \"apprenticeship\". Facing further opposition from abolitionists, the apprenticeship system was abolished in 1838. The British government compensated slave-owners.\nNegated Phrase: with the exception of the territories administered by the East India Company and Ceylon"),
                                  Message(ASSISTANT, "Implication: Slavery was not made illegal in the territories administered by the East India Company in 1834.\nExplanation: This requires reading the passage to know that Slavery was made illegal in the trritories administered by the East India Company in 1844, and also requires understanding that 1834 is before 1844.\nQuestion: Was slavery made illegal in the territories administered by the East India Company in 1834?\nAnswer: No"),
                                  Message(USER, """This implication is just a paraphrase of the passage, since "1834 is before 1844" is common knowledge. A better implication might be: "A slave traveling from Ceylon to Sierra Leone in the 1830s was probably an escaped slave", because this requires reading the passage to know that Sierra Leone was a colony for freed slaves and that slavery was not ended in Ceylon until 1844, and also requires understanding that slaves may have tried to escape their captors.""")
                              ],
                              [
                                  Message(USER, "Passage: Smith's career was cut short by the Great Depression, which nearly put the recording industry out of business, and the advent of sound in film, which spelled the end of vaudeville. She never stopped performing, however. The days of elaborate vaudeville shows were over, but Smith continued touring and occasionally sang in clubs. In 1929, she appeared in a Broadway musical, \"Pansy\". The play was a flop; top critics said she was its only asset.\nNegated Phrase: never stopped performing"),
                                  Message(ASSISTANT, "Implication: Smith sang in clubs after Vaudeville.\nExplanation: This requires reading the passage to know that Smith occasionally sang in clubs, and also requires understanding that this happened after the end of vaudeville. \nQuestion: Did Smith sing in clubs after Vaudeville?\nAnswer: Yes"),
                                  Message(USER, """This implication is just a paraphrase of the passage. A better implication might be: "Smiths big fans were more likely to want to see the Broadway musical 'Pansy' than others.", because this requires reading the passage to know that Smith was the only asset in "Pansy", and also requires understanding that big fans of her music may have endured the otherwise poorly-rated play for a chance to hear her sing.""")
                              ],
                              [
                                  Message(USER, "Passage: Costs of disability pensions are steadily growing in Western countries, mainly in Europe and the United States. It was reported that, in the UK, expenditure on disability pensions accounted for 0.9% of gross domestic product (GDP) in 1980; two decades later it had reached 2.6% of GDP. Several studies have reported a link between increased absence from work due to sickness and elevated risk of future disability pension.\nNegated Phrase: absence from work"),
                                  Message(ASSISTANT, "Implication: Regular attendance at work increases the likelihood of career advancement opportunities.\nExplanation: This requires reading the passage to know that Several studies report on absence from work, and understanding that poor performance at work may lead to fewer career advancement opportunities.\nQuestion: Does regular attendance at work increase the likelihood of career advancement opportunities?\nAnswer: Yes"),
                                  Message(USER, """Although it may be true that regular attendance at work may lead to fewer career advancement opportunities, this is not related to the passage, which is about the link between work attendance and disability pensions. A better implication might be: "Employees who are often absent from work due to sickness likely have a lower quality of life after the end of their career.", because this requires reading the passage to know that absences from work due to sickness is linked to elevated risk of future disability pension, and also requires understading that people on disability pension tend to have lower quality of life than people who are not on disability pension.""")
                              ],
                            ]

    filterer = load_workflow("detect_requires_implication_fewshot")
    if use_PoLL:
        filterer = load_workflow("PoLL", 
                                 workflow=filterer,
                                 models=None, #just use default models
                                 aggregator=(lambda outputs: sum(outputs) >= len(outputs)/2) #for binary True/False outputs, this just returns the most commonly returned output
                                 )

    def workflow(messages:Conversation, instance):

        num_tokens_container = list()

        og_passage  = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue      = instance['original cue'     ]

        print(f"Average tfidf of passage is:\n{average_tfidf(og_passage)}")

        get_phrase, messages, filtering = messages.branch(), messages.branch(), messages.branch()

        negated_phrase = get_phrase.query(f"In the sentence \"{og_sentence}\", what word or phrase is negated by \"{og_cue}\"? Respond with just the word or phrase (including \"{og_cue}\"), without quotation marks or commentary.", num_tokens_container=num_tokens_container)

        messages.append(system_message)
        shuffle(few_shot_examples)
        for example_messages in few_shot_examples:
            for message in example_messages:
                messages.append(message)
        question_answer = messages.query(user_message((og_passage, negated_phrase)), n=8, num_tokens_container=num_tokens_container)
#        print(question_answer) ; input() # # #
        question_answer = [re.sub(r"(.*\n)*Question: *", '', qa) for qa in question_answer]
#        print(question_answer) ; input() # # #

        questions = [re.sub("\n*Answer:(.*\n*)*", '', qa) for qa in question_answer]
        answers = [re.sub(r"(.*\n)*Answer: *", '', qa)    for qa in question_answer]


        #SORT BY TFIDF
        questions_answers = ranked_qs_tfidf(instance, list(zip(questions, answers)))

        #these are the default response -- if non are accepted by the filterer, at least return the best-ranked question
        final_question = questions_answers[0][0]
        final_answer   = questions_answers[0][1]

        #FILTER IN SORTED ORDER - return the best ranked one that is accepted by the filterer
        for question, answer in questions_answers:
            if filterer(filtering.branch(), {"sentence1":og_passage, "sentence2":question}, num_tokens_container=num_tokens_container):
                final_question = question
                final_answer = answer
                break

        num_queries = len(num_tokens_container)
        tokens_in   = sum(t_in  for t_in, t_out in num_tokens_container)
        tokens_out  = sum(t_out for t_in, t_out in num_tokens_container)
        cost = tokens_in / 1_000_000 * 10 + tokens_out / 1_000_000 * 30 #assuming gpt-4-turbo-2024-04-09 pricing retrieved 4/30/2024 from https://openai.com/pricing
        print(f"after {num_queries} queries to the model there were {tokens_in} input tokens and {tokens_out} output tokens, which costs ${cost : .2f}")

        return {"question":final_question, "answer":final_answer}

    return workflow

def _detect_requires_complex_reasoning():
    def workflow(messages:Conversation, instance):
        og_passage = instance['sentence1']
        question = instance['sentence2']
        answer = instance['sentence3']

        complex, simple, answerable = messages.branch(), messages.branch(), messages.branch()
    

        complex_response = complex.query(f"Consider the following passage:\n{og_passage}\n\n Does the question \"{question}\" require discrete reasoning and looking over more than one part of the passage in order to answer it? Your answer must begin with Yes or No.")
        simple_response = simple.query(f"Consider the following passage:\n{og_passage}\n\n question: {question}\n and answer: {answer}\n\nIs the question non-compound, and is the answer simplistic and either a date, number or span of text from the passage/question? Your answer must begin with Yes or No.")
        answerable_response = answerable.query(f"Consider the following passage:\n{og_passage} \n\nIs the question: \"{question}\" exactly answerable with respect to the passage, without making any assumptions? The question should not require any outside knowledge (for example knowledge about a sport, points given, player stats, etc.) to answer. Please look out for any inconsistencies that make the question invalid. Your answer must begin with yes or no.")


        complex_res = "yes" in complex_response.lower()
        simple_res = "yes" in simple_response.lower()
        answerable_res = "yes" in answerable_response.lower()
        response = complex_res and simple_res and answerable_res

        return response
    return workflow

def _generate_conda_questions_by_template():
    question_guidelines = '''Guidelines: Given the passage and a highlighted negated phrase within the passage, first write what is being negated in the passage. Then create a question for each of the below reasoning types. The questions should target the implications of a negated statement, rather than just the factual content of what was or wasn't negated. Do not reuse any words or synonyms from the highlighted negated phrase in the question. Finally, answer the question with either "Yes", "No", "Don't Know", or a span from the question or passage.'''
    system_message = Message(SYSTEM,f'''{question_guidelines}
                             \n\nHere are some examples of reasoning types:
                             \n\nPrecondition:\nPassage: At ﬁrst reluctantly but then with increasing vigour, Galen promoted Hippocratic teaching, including venesection and bloodletting, then unknown in Rome [...]\nNegation Keyword: unknown\nQuestion: Would doctors in Rome regularly have performed venesection?\nExplanation: People can’t do a complicated procedure that they don’t know.
                             \n\nSocial Norms:\nPassage: Passage: On October 8, 1883, the US patent ofﬁce ruled that Edison’s patent was based on the work of William E. Sawyer and was, therefore, invalid . Litigation continued for nearly six years. In 1885, Latimer switched camps and started working with Edison.\nNegation: invalid\nQuestion: From the information given in the passage, would you say that coincidence is the most charitable explanation for what was essentially the same innovation, in much the same way that Newton and Leibniz seemingly discovered calculus independently, without knowing of the other’s progress?\nExplanation: Plagiarism is frowned upon in society, more so than accidentally reaching the same conclusions as someone else.
                             \n\nPsychology:\nPassage: Disraeli later romanticised his origins, claiming his father’s family was of grand Iberian and Venetian descent; in fact Isaac’s family was of no great distinction [...] Historians differ on Disraeli’s motives for rewriting his family history: [...] Sarah Bradford believes "his dislike of the commonplace would not allow him to accept the facts of his birth as being as middle-class and undramatic as they really were\nNegation: dislike\nQuestion: Would Disraeli have been ﬂattered by a biography that explored his middle class upbringing, according to Bradford?\nExplanation: A person such as Disraeli who wants to project a grandiose image of themselves is likely to be unhappy when people discuss mundane aspects about his upbringing.
                             \n\nCause and Effect:\nPassage: Oil produced from palm fruit is called ‘red palm oil’ or just ‘palm oil’... In its unprocessed state, red palm oil has an intense deep red color because of its abundant carotene content. [...]\nNegation: unprocessed\nQuestion: Would a consumer who was primarily interested in the eyehealth beneﬁts of carotenes and lycopene want to shop for palm oils by their color, rather than listening to marketing slogans such as "extra virgin" or "minimally processed"?\nExplanation: A high carotene content causes a deep red color, so a person searching for things with high carotene content can look at their color.
                             \n\nMutual Exclusivity:\nPassage: The waterway system covered much of the country, and by the 1980s Finland had extended roadways and railroads to areas not served by waterways, effectively opening up all of the country’s forest reserves to commercial use.\nNegation: not\nQuestion: Would a person in 1990 taking a nap near a river in Finland be likely to be woken up by a train horn?\nExplanation: It is likely that the government prioritized building roads and railways in places not near waterways
                             \n\nSynecdoche:\nPassage: Al-Libi told the interrogators details about Richard Reid, a British citizen who had joined al-Qaeda and trained to carry out a suicide bombing of an airliner, which he unsuccessfully attempted on December 22, 2001.\nNegation: unsuccessfully\nQuestion: Would al-Qaeda take responsibility for Richard Reid’s suicide bombing attempt?\nExplanation: Richard Reid was a member of the Al Qaeda.
                             ''')
    filterer = load_workflow("detect_requires_implication_fewshot")


    def extract_question_answer(question_answer):
        q_pattern = r"Question: (.*)"
        a_pattern = r"Answer: (.*)"
        q_match = re.search(q_pattern, question_answer)
        
        if q_match:
            question = q_match.group(1).strip()  # Return the question part, stripped of leading/trailing whitespace
        else:
            question = None  # Return None if no "Q:" is found

        a_match = re.search(a_pattern, question_answer)

        if a_match:
            answer = a_match.group(1).strip()  # Return the answer part, stripped of leading/trailing whitespace
        else:
            answer = None  # Return None if no "A:" is found

        return question, answer
    
    def extract_rank_question_answer(text):
        pattern = re.compile(r'Rank: (?P<rank>.+?) Question: (?P<question>.+?) Answer: (?P<answer>.+)')
        lines = text.strip().split('\n')
        extracted_data = []

        for line in lines:
            match = pattern.match(line)
            if match:
                rank = match.group('rank').strip()
                question = match.group('question').strip()
                answer = match.group('answer').strip()
                extracted_data.append((rank, question, answer))
            else:
                print(f"Skipping line due to format error: {line}")

        return extracted_data


    def workflow(messages: Conversation, instance):
        og_passage  = instance['original passage']
        og_cue      = instance['original cue'     ]

        messages, filtering, rank = messages.branch(), messages.branch(), messages.branch()
        messages.append(system_message)

        messages.query(f"Passage: \n{og_passage}\nNegation: {og_cue}", n=8)

        messages.query("Which of these questions best targets the implication of the negated phrase? The question should not reuse any words or synonyms from the negated phrase.")
        question_answer = messages.query("Now ouput just the question and the answer in the format of \"Question: <question>\\nAnswer: <answer>\"")


        questions = []
        answers = []
        for qa in question_answer:
            question, answer = extract_question_answer(qa)
            questions.append(question)
            answers.append(answer)
        questions_answers = list(zip(questions, answers))

        final_question = questions_answers[0][0]
        final_answer = questions_answers[0][1]

        rank_message = f"Original Passage: {og_passage}\n Negation: {og_cue}\n"
        for q, a in questions_answers:
            rank_message = rank_message + f"Question: {q} Answer: {a}\n"
        rank_message = rank_message + "Rank the above questions in order of most to least conforming to the following guidelines: The question should target the implication of the negated phrase and should not reuse any words or synonyms from the negated phrase. Provide the rankings in the format of \"Rank: <rank> Question: <question> Answer: <answer>\", with each rank separated by a new line."

        rankings = rank.query(rank_message)

        data = extract_rank_question_answer(rankings)
        data.sort(key=lambda x: int(x[0]))

        for _, question, answer in data:
            if filterer(filtering.branch(),{"sentence1":og_passage, "sentence2":question}):
                final_question = question
                final_answer = answer
                break
        return {"question": final_question, "answer": final_answer}

    return workflow

def _generate_drop_question_by_template():
    question_guidelines = '''Create a non-compound question that requires discrete reasoning over more than one span of the passage to solve. The answer must be either a number (with units provided), a date, or a span of text from the question/passage.'''
    system_message = Message(SYSTEM,f'''Question Guidelines: {question_guidelines}
        \n\nHere are some examples of types of discrete reasoning questions:
        \n\nSubtraction:\nPassage: That year, his Untitled (1981), a painting of a haloed, black-headed man with a bright red skeletal body, depicted amid the artists signature scrawls, was sold by Robert Lehrman for $16.3 million, well above its $12 million high estimate.\nQuestion: How many more dollars was the Untitled (1981) painting soldfor than the 12 million dollar estimation?
        \n\nComparison:\nPassage: In 1517, the seventeen-year-old King sailed to Castile. There, his Flemish court . . . . In May 1518, Charles traveled to Barcelona in Aragon.\nQuestion: Where did Charles travel to ﬁrst, Castile or Barcelona?
        \n\nSelection:\nPassage: In 1970, to commemorate the 100th anniversary of the founding of Baldwin City, Baker University professor and playwright Don Mueller and Phyllis E. Braun, Business Manager, produced a musical play entitled The Ballad Of Black Jack to tell the story of the events that led up to the battle.\nQuestion: Who was the University professor that helped produce The Ballad Of Black Jack, Ivan Boyd or Don Mueller?
        \n\nAddition:\nPassage: Before the UNPROFOR fully deployed, the HV clashed with an armed force of the RSK in the village of Nos Kalik, located in a pink zone near ˇSibenik, and captured the village at 4:45 p.m. on 2 March 1992. The JNA formed a battlegroup to counterattack the next day.\nQuestion: What date did the JNA form a battlegroup to counterattack after the village of Nos Kalik was captured?
        \n\nCount and Sort:\nPassage: Denver would retake the lead with kicker Matt Prater nailing a 43 yard ﬁeld goal, yet Carolina answered as kicker John Kasay ties the game with a 39-yard ﬁeld goal. . . . Carolina closed out the half with Kasay nailing a 44-yard ﬁeld goal. . . . In the fourth quarter, Carolina sealed the win with Kasay’s 42-yard ﬁeld goal.\nQuestion: Which kicker kicked the most ﬁeld goals?
        \n\nCoreference Resolution:\nPassage: James Douglas was the second son of Sir George Douglas of Pittendreich, and Elizabeth Douglas, daughter David Douglas of Pittendreich. Before 1543 he married Elizabeth, daughter of James Douglas, 3rd Earl of Morton. In 1553 James Douglas succeeded to the title and estates of his father-in-law.\nQuestion: How many years after he married Elizabeth did James Douglas succeed to the title and estates of his father-in-law?
        \n\nOther Arithmetic:\nPassage: Although the movement initially gathered some 60,000 adherents, the subsequent establishment of the Bulgarian Exarchate reduced their number by some 75%.\nQuestion: How many adherents were left after the establishment of the Bulgarian Exarchate?
        \n\nSet of Spans:\nPassage: According to some sources 363 civilians were killed in Kavadarci, 230 in Negotino and 40 in Vatasha.\nQuestion: What were the 3 villages that people were killed in?
        \n\nOther:\nPassage: This Annual Financial Report is our principal ﬁnancial statement of accountability. The AFR gives a comprehensive view of the Department’s ﬁnancial activities ...\nQuestion: What does AFR stand for?
        \n\nPlease create a question for the given passage for each of these discrete reasoning types while adhering to the question guidelines outlined.''')
                
    filterer = load_workflow("detect_requires_complex_reasoning")
    def extract_question_answer(question_answer):
        q_pattern = r"Question: (.*)"
        a_pattern = r"Answer: (.*)"
        q_match = re.search(q_pattern, question_answer)
        
        if q_match:
            question = q_match.group(1).strip()  # Return the question part, stripped of leading/trailing whitespace
        else:
            question = None  # Return None if no "Q:" is found

        a_match = re.search(a_pattern, question_answer)

        if a_match:
            answer = a_match.group(1).strip()  # Return the answer part, stripped of leading/trailing whitespace
        else:
            answer = None  # Return None if no "A:" is found

        return question, answer
    
    def extract_rank_question_answer(text):
        pattern = re.compile(r'Rank: (?P<rank>.+?) Question: (?P<question>.+?) Answer: (?P<answer>.+)')
        lines = text.strip().split('\n')
        extracted_data = []

        for line in lines:
            match = pattern.match(line)
            if match:
                rank = match.group('rank').strip()
                question = match.group('question').strip()
                answer = match.group('answer').strip()
                extracted_data.append((rank, question, answer))
            else:
                print(f"Skipping line due to format error: {line}")

        return extracted_data


    def workflow(messages: Conversation, instance):
        og_passage = instance["Original Passage"]
        messages, filtering, rank = messages.branch(), messages.branch(), messages.branch()
        messages.append(system_message)

        messages.query(f"Passage: {og_passage}", n=8)
        question_answer = messages.query(f"Which of the generated questions best conforms to the Question Guidelines: \"{question_guidelines}\"? Please provide just the question and the answer in the form of \"Question: <question>\\nAnswer: <answer>\".")

        questions = []
        answers = []

        for qa in question_answer:
            question, answer = extract_question_answer(qa)
            questions.append(question)
            answers.append(answer)
        questions_answers = list(zip(questions, answers))

        final_question = questions_answers[0][0]
        final_answer = questions_answers[0][1]

        rank_message = ""
        for q, a in questions_answers:
            rank_message = rank_message + f"Question: {q} Answer: {a}"
        rank_message = rank_message + f"Rank the above questions in order of most to least conforming to the following guidelines: {question_guidelines}. Provide the rankings in the format of \"Rank: <rank> Question: <question> Answer: <answer>\", with each rank separated by a new line."

        rankings = rank.query(rank_message)

        data = extract_rank_question_answer(rankings)

        data.sort(key=lambda x: int(x[0]))

        for _, question, answer in data:
            if filterer(filtering.branch(), {"sentence1":og_passage, "sentence2":question, "sentence3":answer}):
                final_question = question
                final_answer = answer
                break
        return {"question":final_question, "answer":final_answer}

    return workflow

def _generate_drop_question_by_genie():
    system_message = Message(SYSTEM, '''Given the passage, create a question that requires complex reasoning over the passage. The question must have a simple answer that is explicitly either a date, a number, or a span of text from the question/passage. Most importantly the question must require reasoning over more than one part of the passage to answer. The question should be singular, not compound. Please provide the question and the answer.''')

    few_shot_examples = [
        [
            Message(USER, "Passage: That year, his Untitled (1981), a painting of a haloed, black-headed man with a bright red skeletal body, depicted amid the artists signature scrawls, was sold by Robert Lehrman for $16.3 million, well above its $12million high estimate."),
            Message(ASSISTANT, "Question: How many more dollars was the Untitled (1981) painting sold for than the 12 million dollar estimation? \nAnswer: 4300000")
        ],
        [
            Message(USER, "Passage: Ferdinand died in January 1516 and was succeeded by his mentally unstable daughter Joanna. Within a few weeks, her son proclaimed himself her co-ruler as King Charles I of Castile and Aragon. Charles had been raised in Netherlands and his affairs were mostly controlled by the Flemish noble William de Cro\u00ff, sieur de Chi\u00e8vres.  In 1517, the seventeen-year-old King sailed to Castile, where he was formally recognised as King of Castile.  There, his Flemish court provoked much scandal, as de Cro\u00ff shamelessly sold government privileges for personal money and installed other Flemish nobles into government offices.  In May 1518, Charles traveled to Barcelona in Aragon, where he would remain for nearly two years. Here, he haggled with Aragon's slightly stronger cortes, the Generalitat, for privileges and his formal recognition as King of Aragon. Aragon managed to maintain more local control than Castile did, but mostly because Aragon was poorer and there was no point in pressing the issue for extra tax money that wasn't there to be collected. In 1519, the King's paternal grandfather, Holy Roman Emperor Maximilian I, died.  Charles competed with King Francis I of France to win the imperial election by aggressively bribing prince-electors.  Charles won, becoming Emperor Charles V. He left Aragon to return to Castile to raise funds to pay down the debts he had incurred in the election.  The taxes granted to Charles at a Castilian cortes in Corunna would help spark the Revolt of the Comuneros of Castile.  Of more importance for Aragon, in the summer of 1519 Charles granted his permission to the Germanies to arm themselves against the raiding Muslim fleets. While permission had previously been granted under Ferdinand, Charles was able to force the Valencian nobles to accept this decision."),
            Message(ASSISTANT, "Question: Where did Charles travel to ﬁrst, Castile or Barcelona? \nAnswer: Castile")
        ],
        [
            Message(USER, "Passage: The site of the battle is located near U.S. Highway 56, about three miles  east of Baldwin City, and is partially within Robert Hall Pearson Memorial Park, designated by the state of Kansas in honor of one of Brown and Shore's fighters who gave a handwritten account of the battle. Signs placed throughout the battle site point out where the battle began and ended. Efforts are underway to preserve both the Pearson Memorial Park and the Ivan Boyd Prairie Preserve across the road. In 1970, to commemorate the 100th anniversary of the founding of Baldwin City, Baker University professor and playwright Don Mueller  and Phyllis E. Braun, Business Manager, produced a musical play entitled The Ballad Of Black Jack to tell the story of the events that led up to the battle. The Ballad Of Black Jack played as part of the city's Maple Leaf Festival from 1970-83 and again from 2001-05. It also played in nearby Lawrence in 1986 and in 2006 and 2007 as a part of Lawrence's Civil War On The Western Frontier program. In 2012 the National Park Service designated the battlefield a National Historic Landmark."),
            Message(ASSISTANT, "Question: Who was the University professor that helped produce The Ballad Of Black Jack, Ivan Boyd or Don Mueller? \nAnswer: Don Mueller")
        ],
        [
            Message(USER, "Passage: Before the UNPROFOR fully deployed, the HV clashed with an armed force of the RSK in the village of Nos Kalik, located in a pink zone near \u0160ibenik, and captured the village at 4:45\u00a0p.m. on 2 March 1992. The JNA formed a battlegroup to counterattack the next day. The JNA battlegroup, augmented by elements of the 9th Military Police Battalion, deployed at 5:50\u00a0a.m. and clashed with the HV force in Nos Kalik. However, the JNA counterattack failed. The HV captured 21 RSK troops in Nos Kalik, intent on exchanging the prisoners for Croats held under arrest in Knin. Following negotiations, the HV agreed to pull back on 11 April, but later declined to do so, claiming deteriorating security at the battlefield in general prevented the withdrawal. Several Serb-owned houses in Nos Kalik were torched after the HV captured the village. The HV clashed with units subordinated to the 180th Motorised Brigade of the JNA in a pink zone near Zadar on 17-22 May. While the JNA repelled attacks in most areas around Zadar and Stankovci, the HV managed to cut a JNA base at the Kri\u017e Hill away from the rest of the force on 17 May. The JNA outpost occupied high ground overlooking the surrounding area, including Zadar. It housed radar equipment and was used as an artillery observer post. The JNA attempted to relieve the besieged garrison in the next few days, however the attempts failed and the base surrendered to the HV on 22 May. The attack and capture of the Kri\u017e Hill, codenamed Operation Jaguar, was carried out by the 2nd Battalion of the 159th Infantry Brigade of the HV, supported by artillery of the 112th Infantry Brigade."),
            Message(ASSISTANT, "Question: What date did the JNA form a battlegroup to counterattack after the village of Nos Kalik was captured? \nAnswer: 3 March 1992")
        ],
        [
            Message(USER, "Passage: Coming off from their divisional win over the Buccaneers, the Panthers stayed at home for a Week 15 interconference duel with the Denver Broncos. In the first quarter, Carolina trailed early as Broncos QB Jay Cutler completed a 7-yard TD pass to RB P.J. Pope. Carolina soon responded with QB Jake Delhomme completing a 15-yard TD pass to WR Steve Smith. Denver would retake the lead with kicker Matt Prater nailing a 43-yard field goal, yet Carolina answered as kicker John Kasay ties the game with a 39-yard field goal. In the second quarter, Carolina took the lead with rookie RB Jonathan Stewart getting a 2-yard TD run. Carolina closed out the half with Kasay nailing a 44-yard field goal. In the third quarter, Carolina increased its lead with RB DeAngelo Williams's 56-yard TD run for the only score of the period. In the fourth quarter, Carolina sealed the win with Kasay's 42-yard field goal."),
            Message(ASSISTANT, "Question: Which kicker kicked the most field goals?\nAnswer: John Kasay")
        ],
        [
            Message(USER, "Passage: James Douglas was the second son of Sir George Douglas of Pittendreich, Master of Angus, and Elizabeth Douglas, daughter David Douglas of Pittendreich. He wrote that he was over 61 years old in March 1578, so was probably born around 1516. Before 1543 he married Elizabeth, daughter of James Douglas, 3rd Earl of Morton. In 1553 James Douglas succeeded to the title and estates of his father-in-law, including Dalkeith House in Midlothian, and Aberdour Castle in Fife. Elizabeth Douglas and her two elder sisters, who were married to Regent Arran and Lord Maxwell, suffered from mental ill-health. Their children either did not survive to adulthood, or in the case of three daughters were declared legally incompetent in 1581. James also had five illegitimate children At the start of war of the Rough Wooing, James and his brother David communicated with Henry VIII of England on the possibility of their surrendering Tantallon Castle to the English army that burnt Edinburgh in 1544. However, four years later he defended Dalkeith Palace against the English and was captured in June 1548, \"sore hurt on the thigh \" and taken as a hostage to England. After the Treaty of Boulogne brought peace, in 1550 James returned from captivity in England and was exchanged for the English soldier John Luttrell, and began to use his title of \"Earl of Morton.\" In 1559 James's political activities and allegiances during the Scottish Reformation were at first equivocal, but in February 1560 he signed the Treaty of Berwick which invited an English army into Scotland to expel the Catholic regime of Mary of Guise. He took part in the unsuccessful embassy to England in November 1560 to treat for the marriage of Elizabeth I of England to James Hamilton, 3rd Earl of Arran."),
            Message(ASSISTANT, "Question: How many years after he married Elizabeth did James Douglas succeed to the title and estates of his father-in-law?\nAnswer: 10")
        ],
        [
            Message(USER, "Passage: In the meantime, some Bulgarian leaders tried to negotiate the establishment of a Bulgarian Uniate Church. The movement for union with Rome led to the initial recognition of a separate Bulgarian Catholic Millet by the Sultan in 1860. The Sultan issued a special decree  for that occasion. Although the movement initially gathered some 60,000 adherents, the subsequent establishment of the Bulgarian Exarchate reduced their number with some 75%. The Bulgarian \"Church Struggle\" was resolved finally with a Sultan decree in 1870, which established the Bulgarian Exarchate.  The act also instituted the Bulgarian Orthodox Millet - an entity combining the modern notion for a nation with the Ottoman principle of Millet. It also turned the Bulgarian Exarch into both a religious leader and an administrative head of the Millet. The new entity enjoyed internal cultural and administrative autonomy. However, it excluded non-Orthodox Bulgarians and, thus, failed to embrace all representatives of the Bulgarian ethnos. Scholars argue that the millet system was instrumental to transforming the Bulgarian Exarchate into an entity that promoted ethnoreligious nationalism amongst Orthodox Bulgarians. On 11 May 1872 in the Bulgarian St. Stephen Church in Constantinople, which had been closed by the Ecumenical Patriarch's order, the Bulgarian hierarchs, celebrated a liturgy, whereafter the autocephaly of the Bulgarian Church was declared. The decision on the unilateral declaration of autocephaly by the Bulgarian Church was not accepted by the Patriarchate of Constantinople. In this way, the term phyletism was coined at the Holy pan-Orthodox Synod that met in Istanbul on 10 August. The Synod issued an official condemnation of  ecclesiastical nationalism, and declared on 18 September the  Bulgarian Exarchate schismatic."),
            Message(ASSISTANT, "Question: How many adherents were left after the establishment of the Bulgarian Exarchate?\nAnswer: 15000")
        ],
        [
            Message(USER, "Passage: Tikvesh uprising  was an uprising in the Tikve\u0161 region of Macedonia in late June 1913. It was organized by the Internal Macedonian Revolutionary Organization  against the Serbian government in Vardar Macedonia and took place behind the Serbian lines during the Second Balkan War. IMRO acted in close coordination with the Bulgarian army generals in Macedonia, whose troops at the time were located on the left bank of the Vardar river. The rebellion started prematurely on June 15, 1913, after the secret uprising conspiracy had been revealed by the local Serbian authorities. The organisers had planned to start armed resistance against the oppressors after the Bulgarian Army had begun operations in the region. The rebellion spread in the regions of Kavadarci, Negotino and the village of Vatasha. Two large rebel groups were set up with leaders Doncho Lazarov and Mishe Shkartov. The Serbian army unit in Negotino was attacked and forced out from the town, Kavadarci and Vatasha were liberated soon after. The rebellions set up a provisional Bulgarian government in these settlements. Reorganized Serbian army troops and irregulars led by Vasilije Trbi\u0107 were sent to crush the uprising. On June 25, after realising that help from the Bulgarian army would not be coming soon, the rebels moved out from the towns. In the following days the Serbian army brutally suppressed the uprising and terrorized the Bulgarian population in the rebelling regions. According to some sources 363 civilians were killed in Kavadarci, 230 - in Negotino and 40 - in Vatasha."),
            Message(ASSISTANT, "Question: What were the 3 villages that people were killed in?\nAnswer: Kavadarci, Negotino, Vatasha")
        ]
    ]

    filterer = load_workflow("detect_requires_complex_reasoning")

    def extract_question_answer(question_answer):
        q_pattern = r"Question: (.*)"
        a_pattern = r"Answer: (.*)"
        q_match = re.search(q_pattern, question_answer)
        
        if q_match:
            question = q_match.group(1).strip()  # Return the question part, stripped of leading/trailing whitespace
        else:
            question = None  # Return None if no "Q:" is found

        a_match = re.search(a_pattern, question_answer)

        if a_match:
            answer = a_match.group(1).strip()  # Return the answer part, stripped of leading/trailing whitespace
        else:
            answer = None  # Return None if no "A:" is found

        return question, answer

    def workflow(messages: Conversation, instance):
        og_passage = instance["passage"]
        messages, filtering = messages.branch(), messages.branch()
        messages.append(system_message)
        shuffle(few_shot_examples)
        for example_messages in few_shot_examples:
            for message in example_messages:
                messages.append(message)
        
        question_answer = messages.query(f"Passage: {og_passage}", n=8)

        questions = []
        answers = []
        for qa in question_answer:
            question, answer = extract_question_answer(qa)
            questions.append(question)
            answers.append(answer)
        questions_answers = list(zip(questions, answers))
        
        final_question = questions_answers[0][0]
        final_answer = questions_answers[0][1]

        for question, answer in questions_answers:
            if filterer(filtering.branch(), {"sentence1":og_passage, "sentence2":question, "sentence3":answer}):
                final_question = question
                final_answer = answer
                break
        
        return {"question":final_question, "answer":final_answer}
    return workflow

def _human_drop_question():
    system_text = '''This task involves creating a question from a given passage that involve some kind of complex reasoning.
            The answer to the question can be words from the passage, dates, or numbers.  The most important point is that the
            question requires looking at more than one part of the passage to answer.  We will make sure that the question is
            sufficiently complex by running a simple question answering system on your question; if the system gets the answer
            right, the question is too easy. 
            
            Below, we provide some example questions that involve different kinds of reasoning.  Try to use a variety of
            reasoning types in the questions you come up with, and also have a variety of answer types (spans, numbers, dates).
            A <b><i>span</i></b> is a continuous phrase taken directly from the passage or question. Please restrict each span to five words.
            You can either separate a span into multiple spans if the answer is a list. If you are unable to do so, please try writing a more specific question.
            A <b><i>number</i></b> type answer can include a digit specifying an actual value. Number-type answer can only accept a <i>"How many ..."</i> type question.
            So remember to phrase the corresponding question for any number-type answer correctly. For instance, <i>"How long was the touchdown pass?"</i> can
            be phrased as <i>"How many yards was Flacco's touchdown pass?"</i>. Please <b>AVOID</b> creating questions which are either very vague
            like <i>"Which is the home or away team?"</i> or do not require complex reasoning and just rely on parsing scores "9-6" without
            any arithmetic operations on these scores.
            
            Few example of bad questions and good questions:
        
            Hoping to rebound from their home loss to the Raiders, the Broncos flew
            to The Meadowlands for a Week 13 duel with the New York Jets, considered one of the best teams in the
            league, fresh off their victory over the undefeated Tennessee Titans. In the first quarter, Denver drew
            first blood as safety Vernon Fox returned a fumble 23 yards for a touchdown.  The Jets would respond
            with RB Thomas Jones getting a 59-yard TD run.  The Broncos would answer with QB Jay Cutler completing
            a 59-yard TD pass to rookie WR Eddie Royal, along with kicker Matt Prater getting a 25-yard field goal.
            In the second quarter, New York drew close as Jones got a 29-yard TD run.  The Broncos would reply with
            rookie RB Peyton Hillis getting a 1-yard TD run, while Prater got a 35-yard field goal. In the third quarter,
            the Jets tried to rally as kicker Jay Feely nailed a 30-yard field goal.  In the fourth quarter, Denver
            pulled away as Cutler completed a 36-yard TD pass to WR Brandon Stokley. The Broncos won the match with 34-17.

            Bad:
                Question: How many field goals did Matt Prater kick?
                Reason: Just counts all the occurences of Prater in the passage without any complex reasoning
            
            Good:
                Question: How many field goals longer than 28-yards did Matt Prater kick?
                Reason: Filters out the occurence of Prater based on a rule

            Bad:
                Question: How many field goals did he kick?
                Reason: Ambiguous usage of pronoun
            
            Good:
                Question: How many field goals did Matt Prater kick in the second quarter?
                Reason: Uses correct name of the person

            Bad:
                Question: How many points did Broncos score in the first quarter ?
                Reason: Uses domain knowledge of how much a field goal or a touch down is worth
            
            Good:
                Question: How many touchdowns did Broncos make before halftime?
                Reason: Just counts the occurences of touchdowns
                    
            Bad:
                Question: What was the final score of Broncos?
                Reason: Parses the string "34-17" to get the answer "34" no complex reasoning is needed
            
            Good:
                Question: How many yards longer was Prater's second field goal over his first one?
                Reason: Performs subtraction and uses the pronouns unambiguously
                
            Bad:
                Question: Which was the home team?
                Reason: Needs language understanding and not much arithmetic to answer

            Good:
                Question: Who threw the longest touchdown?
                Reason: Complex question which needs to extract a list of values and sort them

        Due to the low quality and quantity of multiple span type question-answers, we are providing
        more samples of such questions. Please try to create such questions as well to add diversity.

            Bad:
                    Question: How long were all of the touchdowns made in the game?
                    Answer: "59-yard", "29-yard", "1-yard", "36-yard"
                    Reason: Looks ar all the occurences of touchdowns in the passage without any complex reasoning

            Good:
                    Question: How long were each of Jay Cutler's touchdowns?
                    Answer: "59-yard", "36-yard"
                    Reason: Filters out the occurence of touchdowns by Cutler 
            
            Bad:
                    Question: List all field goals in decreasing order
                    Answer: "35-yard", "30-yard", "25-yard"
                    Reason: Lists all the values without any complex reasoning

            Good:
                    Question: What are the top two longest field goals made?
                    Answer: "35-yard", "30-yard"
                    Reason: Filters and then sorts
            
            Bad:
                    Question: Which players made a field goal?
                    Answer: "Jay Feely", "Matt Prater"
                    Reason: Just looks at all the occurences of field goal
            
            Good:
                    Question: Which players made field goals longer than 29-yards?
                    Answer: "Jay Feely", "Matt Prater"
                    Reason: Filters sorted field goals list on a condition
            
            Bad:
                    Question: Which players made a touchdown?
                    Answer: "Jay Feely", "Matt Prater"
                    Reason: Just looks at all the occurences of touchdown

            Good:
                    Question: Which players made a field goal by halftime?
                    Answer: "Matt Prater"
                    Reason: Filters sorted field goal list on a condition

    Let's write a question now!
    
    The Rules of the task are as follows:
        - Given a passage, you need to create a question that can be answered from the passage.
        - Once you create the question, you need to write its answer, either in the form of a date, a number, or spans
            copied directly from the passage.
        - Only create ONE question and ONE answer for each passage.
'''
    system_message = Message(SYSTEM, system_text)

    def workflow(messages: Conversation, instance):
        og_passage = instance["passage"]
        messages.append(system_message)
        question_answer = messages.query(f"Passage: {og_passage}")
        return question_answer[0]

    return workflow





def _generate_compositional_edit():
    system_message = Message(SYSTEM, "Given the passage and a list of questions, choose one of the questions to edit. The edit required will be to introduce an additional reasoning step that will be required to answer the question. An example of multiple reasoning steps would be to find two values and perform some calculation on those values. Please make the edit in any way that introduces another reasoning step. Make sure the question remains answerable and coherent with respect to the passage, and that the answer remains either a number, a date, or a span of text from the passage/question. Also ensure that the generated question is not a compound question. Please explain why the edit introduces another complex reasoning step.")

    def workflow(messages: Conversation, instance):
        og_passage = instance["passage"]
        qa_pairs = instance["qa_pairs"]

        questions = []
        for qa_pair in qa_pairs:
            questions.append(qa_pair["question"])

        messages.append(system_message)

        user_message = f"Passage: {og_passage}\n"

        for question in questions:
            user_message = user_message + f"Question: {question}\n"
        messages.query(user_message)

        return messages.query("Now return just the generated edited question in the form of \"Question: <question>\"")
    
    return workflow

def _detect_adds_reasoning_step():

    def workflow(messages: Conversation, instance):
        og_passage = instance["passage"]
        og_question = instance["og_question"]
        edit_question = instance["question"]

        non_compound, adds_reasoning, coherent = messages.branch(), messages.branch(), messages.branch()

        compound_response = non_compound.query(f"Question: {edit_question}\nIs the above question a compound question, meaning that it contains more than one question in it? Please start your answer with either \"yes\" or \"no\".")
        adds_reasoning.query(f"Passage: {og_passage}\nOriginal Question: {og_question}\nPlease identify the individual reasoning steps required to answer the question.")
        adds_reasoning.query(f"Edited Question: {edit_question}\nNow identify the individual reasoning steps required to answer the edited question.")
        reasoning_response = adds_reasoning.query("Are the number of reasoning steps required to answer the edited question greater than the number required to answer the original question? Please start your answer with either \"yes\" or \"no\".")
        coherent_response = coherent.query(f"Passage: {og_passage}\nEdited Question: {edit_question}\nIs the edited question coherent with respect to the passage and answerable with either a number, a date, or a span of text from the question/passage? Please start your answer with either \"yes\" or \"no\".")

        return "no" in compound_response.lower() and "yes" in reasoning_response.lower() and "yes" in coherent_response.lower()

    return workflow

def extract_question(questions):
        q_pattern = r"Question: (.*)"
        q_match = re.search(q_pattern, questions)

        if q_match:
            question = q_match.group(1).strip()
        else:
            question = None
        return question

def _generate_compositional_genie():
    system_message = Message(SYSTEM, "Given the passage and the original question, identify the individual reasoning steps that are required to answer the question.")

    filterer = load_workflow("detect_adds_reasoning_step")

    def workflow(messages: Conversation, instance):
        og_passage = instance["original passage"]
        og_question = instance["generated question"]

        messages, filtering = messages.branch(), messages.branch()

        messages.append(system_message)

        messages.query(f"Passage: {og_passage}\nQuestion: {og_question}")

        messages.query("Now add a reasoning step to the identified steps. Then edit the question so this extra reasoning step is required to answer the question. Ensure the edited question is not compound (there is only one question in the question), and that the answer remains either a number, a date, or a span of text from the question/passage. Ensure the added reasoning step is one of the following types:\nAddition\nSubtraction\nSelection\nComparison\nCount and Sort\nCoreference Resolution\nSet of Spans\nOther Arithmetic", n=8)

        qs = messages.query("Now return just the generated edited question in the form of \"Question: <question>\"")

        questions = []
        for q in qs:
            question = extract_question(q)
            questions.append(question)

        final_question = questions[0]

        for question in questions:
            if filterer(filtering.branch(), {"passage":og_passage, "og_question":og_question, "question":question}): 
                final_question = question
                break

        return final_question
    
    return workflow

def _generate_compositional_genie_human():
    system_message = Message(SYSTEM, "Given the passage and the original question, identify the individual reasoning steps that are required to answer the question.")

    filterer = load_workflow("detect_adds_reasoning_step")
    def workflow(messages: Conversation, instance):
        og_passage = instance["passage"]
        qa_pairs = instance["qa_pairs"]

        shuffle(qa_pairs)
        og_question = qa_pairs[0]["question"]

        messages, filtering = messages.branch(), messages.branch()

        messages.append(system_message)

        messages.query(f"Passage: {og_passage}\nQuestion: {og_question}")

        messages.query("Now add a reasoning step to the identified steps. Then edit the question so this extra reasoning step is required to answer the question. Ensure the edited question is not compound (there is only one question in the question), and that the answer remains either a number, a date, or a span of text from the question/passage. Ensure the added reasoning step is one of the following types:\nAddition\nSubtraction\nSelection\nComparison\nCount and Sort\nCoreference Resolution\nSet of Spans\nOther Arithmetic", n=8)

        qs = messages.query("Now return just the generated edited question in the form of \"Question: <question>\"")

        questions = []
        for q in qs:
            question = extract_question(q)
            questions.append(question)

        final_question = questions[0]

        for question in questions:
            if filterer(filtering.branch(), {"passage":og_passage, "og_question":og_question, "question":question}): 
                final_question = question
                break

        return f"Original Question: {og_question}\n\nEdited Question: {final_question}"
    
    return workflow

def _detect_inverts_semantic():
    def workflow(messages: Conversation, instance):
        og_passage = instance["og_passage"]
        og_question = instance["og_question"]
        question = instance["question"]

        coherent, inverts_semantic = messages.branch(), messages.branch()

        coherent_response = coherent.query(f"Passage: {og_passage}\nQuestion: {question}\nIs the edited question coherent with respect to the passage and answerable with either a number, a date, or a span of text from the question/passage? Please start your answer with either \"yes\" or \"no\".")
        inverts_semantic_response = inverts_semantic.query(f"Original Question: {og_question}\nEdited Question: {question}\nDoes the edited question invert the semantics of some part of the original question? For example some semantic inversions would be changing shortest to longest, later to earlier, or how many countries to which countries. Please start your answer with either \"yes\" or \"no\".")

        return "yes" in inverts_semantic_response.lower() and "yes" in coherent_response.lower()
    
    return workflow

def _generate_semantic_genie():
    system_message = Message(SYSTEM, "Given the passage and the original question, invert the semantics of one part of the question. For example some semantic inversions would be changing shortest to longest, later to earlier, or how many countries to which countries. Make sure the question remains answerable and coherent with respect to the passage. Please output in the format of \"Question: <question>\nExplanation: <explanation>\".")

    filterer = load_workflow("detect_inverts_semantic")

    def workflow(messages: Conversation, instance):
        og_passage = instance["Original Passage"]
        og_question = instance["Generated Question"]

        messages, filtering = messages.branch(), messages.branch()

        messages.append(system_message)

        qs = messages.query(f"Passage: {og_passage}\nQuestion: {og_question}", n=8)

        questions = []
        for q in qs:
            question = extract_question(q)
            questions.append(question)
        
        final_question = questions[0]

        for question in questions:
            if filterer(filtering.branch(), {"og_passage":og_passage, "og_question":og_question, "question":question}): 
                final_question = question
                break

        return final_question
    
    return workflow

def _generate_semantic_edit():
    system_message = Message(SYSTEM, "Given the passage and a list of questions, choose one of the questions to edit. The edit required is to invert the semantics of one part of the question. For example some semantic inversions would be changing shortest to longest, later to earlier, or how many countries to which countries. Make sure the question remains answerable and coherent with respect to the passage. Please explain why the edit includes a semantic inversion.")

    def workflow(messages: Conversation, instance):
        og_passage = instance["passage"]
        qa_pairs = instance["qa_pairs"]

        questions = []
        for qa_pair in qa_pairs:
            questions.append(qa_pair["question"])

        messages.append(system_message)

        user_message = f"Passage: {og_passage}\n"

        for question in questions:
            user_message = user_message + f"Question: {question}\n"
        messages.query(user_message)
        return messages.query("Now return just the generated edited question in the form of \"Question: <question>\"")
    
    return workflow

def _detect_temporal_edit():
    def workflow(messages: Conversation, instance):
        og_passage = instance["og_passage"]
        edited_passage = instance["edited_passage"]

        coherence, temporal_edit = messages.branch(), messages.branch()

        coherence_response = coherence.query(f"Passage: {edited_passage}\n\nIs the passage coherent? Please start your answer with either \"yes\" or \"no\".")
        temporal_edit_response = temporal_edit.query(f"Original Passage: {og_passage}\nEdited Passage: {edited_passage}\n\nDoes the edited passage do complete one of the following two changes with respect to the original passage:\n\n1. Change the order that the events show up in the passage\n2. Change the dates of the events so their temporal order changes\n\nPlease start your answer with either \"yes\" or \"no\".")

        return "yes" in temporal_edit_response.lower() and "yes" in coherence_response.lower()
    
    return workflow

def _generate_temporal_genie():
    system_message = Message(SYSTEM, "Given a passage, choose two distinct events with dates from the passage.")
    filterer = load_workflow("detect_temporal_edit")
    def workflow(messages: Conversation, instance):
        og_passage = instance["passage"]

        messages, filtering = messages.branch(), messages.branch()
        messages.append(system_message)

        messages.query(f"Original Passage: {og_passage}", n=8)
        edited_passages = messages.query("Now edit the original passage with one of the following edits for the two events chosen:\n\n1. Change the order that the events show up in the passage\n2. Change the dates of the events so their temporal order changes\n\nEnsure that the passage remains coherent. Just output the edited passage.")

        final_passage = edited_passages[0]

        for passage in edited_passages:
            if filterer(filtering.branch(), {"og_passage":og_passage, "edited_passage":passage}):
                final_passage = passage
                break
        return final_passage
    
    return workflow

def _human_instruction_full():
    system_text = "In this task you will read passages with a negated statement highlighted. Negated statements indicate something didn’t happen or something is not the case. They are often indicated by words such as- **'not', 'never', 'in the absence of', 'without',** etc., but can also be indicated by words that start with **un, im, in, il** etc. such as **un**happy or **il**legal, which may indicate a person is not happy or an activity is not legal.\nThis task will have three stages. **In the first stage**, you will be asked to rewrite the passage in three different ways-\n1. rewriting the negated statement such that the new sentence has the same meaning but uses different words,\n2. modifying what is being negated,\n3. undoing the negation.\n**In the second stage of the task**, you will need to ask a question about the implication of the thing that didn't happen in the original passage.\nFor example, for the statement '**Unlike** Disney animation, where the emphasis is on the movement, anime emphasizes the art quality and let limited animation techniques make up for the lack of time spenton movement.'\nA good question would be 'Would you expect to see more fast action or elaborate scenery in Disney animation?', since the original passage says anime is not like disney animation since it doesn't focus on movement but on art quality, and fast action usually features a lot of movement- it is more likely that Disney animation would have fast action.\n**In the third stage of the task**, you will provide answers to the constructed question for the original passage, as well as for the three additional rewritten passages you constructed.\nStage 1:\nIn the first stage of the task, you will get a passage for the task.You will then be asked to make edits to the provided passage. We request three kinds of changes to the original passage:\n1. Rewrite the highlighted sentence, such that the new sentence you construct has the same meaning as the original, but the word or phrase that indicates the thing didn’t happen is no longer present.\n2. Rewrite the highlighted sentence and change what is being negated.\n3. Rewrite the highlighted sentence such that what **was** negated in the original passage, is no longer negated.\nIn all cases, please change other parts of the passage as needed to make the passage coherent.\nTutorial:\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma andHurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nEDIT #1: Rewrite Sentence\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it incurs zero processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nExplanation: We rewrite 'does not incur any processing or other fees for iTunes donations' to 'incurs zero processing or other fees for iTunes donations', which describes the same negated statement in different words. In particular, we sucessfully avoided using words like 'no', 'not', 'never' etc., while doing this rewrite.\nEDIT #2: Change the Effect of the Negation\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing fees for iTunes donations (though it may collect additional fees), sending most of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nExplanation: We rewrite 'does not incur any processing or other fees for iTunes donations' to 'does not incur any processing fees for iTunes donations (though it may collect additional fees)'', which changed the effect of the negation from extending to both processing and other fees (original), to only processing fees (edited).\nEDIT #3: Undo the Negation\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it incurs only minimal processing and other fees for iTunes donations , sending most of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nExplanation: We rewrite 'does not incur any processing or other fees for iTunes donations' to 'incurs only minimal processing and other fees for iTunes donations', which undid the negation by stating that Apple collects oth processing and other fees.\n**TIP #1:** We recommend constructing the passages such that they are as similar to each other as possible.\n**TIP #2:** For Edit #1 (rewrite the negation), we would appreciate if you can try to rewrite the sentence such that it does not use words such as 'no', 'not', 'never', but still has the same meaning as the original sentence.\n**TIP #3:** For Edit#3 (undo the negation), you can try to use a different negation word somewhere in the sentence if possible. For example, changing 'The United States Task Force in 2016 found it was unclear if screening was beneficial or harmful among children in whom there is no concern' to 'The United States Preventive Services Task Force in 2016 found it was beneficial to screen children in whom there is no concern, and **unlikely** to be harmful'.\nStage 2\nThe second stage will involve asking a question related to the negated statement. The highlighted line in the original passage will describe something that does *not* happen, or is not the case. The question you pose must be about the consequences of the thing not happening.\nTutorial:\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma andHurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nThe highlighted sentence describes something that does not happen 'Apple emphasizes that it oes not incur any processing or other fees for iTunes donations'.\nYou will now ask a question about the implications of the thing that didn’t happen, and fill in your answer to the question. Potential questions could be:\nQ1: Does Apple make a profit through ITunes donations?\nQ2: Does Apple lose money on ITunes donations?\nQ3: Does Apple pass on the entirety of ITunes donations?\nHow to construct good questions?\nThese questions look very similar to each other (largely using the same words), but have different answers. We would like you to construct similar questions. If using this question format, try to construct questions such that one question's answer is 'yes', one question's answer is 'no'. and one question's answer is 'don't know'. Also try to ensure that the answers to these questions will change for the different passages you constructed.\n**TIP:** It is easiest to start with one question, and try to change it so that you would get a different answer.\n**Recommended question-answer formats are:**\n1. 'Does **[ASSERTION]**?', Answer choices: a) Yes b) No c) Don't know\n**Example**: 'Does **[Apple pass on the entirety of ITunes donations]**?'\n2. 'Is **[X]** or **[Y]** **[condition]**?', Answer choices: a) **X** b) **Y**\n'Would you expect **[X]** or **[Y]** **[condition]**?'', Answer choices: a) **X** b) **Y**\n**Example:** 'Does Apple **[make a profit]** or **[lose money** on **[iTunes donations]**?\n**TIP:** We recommend constructing the first question such that it targets the implication of the negation. The second and third questions can be constructed by making slight edits to the first question such that the answer to the first question changes. Try to avoid constructing questions which have the same answer.\nStage 3\nYou will then provide the answers for the same set of questions, for the original passage and for each of the three passages you constructed in stage 1. If your questions have been constructed correctly, some of their answers should change for the different passages.\Tutorial:\nOriginal Passage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma andHurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nQuestions:\nQ1: Does Apple make a profit through ITunes donations?\nAnswer: No\nExplanation: Since the sentence says that apple does not collect any processing or other fees on top of donations consequence: it is unlikely they make a profit\nQ2: Does Apple lose money on ITunes donations?\nAnswer: Don't know\nExplanation:The sentence says that Apple does not collect any processing or other fees on top of donations, however there is not enough information available in the passage to know if Apple is losing money on ITunes donations. For example, they might not have any processing fees in which case they neither make a profit or a loss.\nQ3: Does Apple pass on the entirety of ITunes donations?\nAnswer: Yes\nExplanation: Since the sentence says that apple does not collect any processing or other fees on top of donations, and later says 100% is directed towards relief efforts, it is likely they pass on the entire donation.\nEDIT #1: Rewrite Sentence\nFor Edit #1, all three answers remain the same as for the original passage, as the passage has the same meaning as the original.\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it incurs zero processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nQuestions:\nQ1: Does Apple make a profit through ITunes donations?\nAnswer: No\nQ2: Does Apple lose money on ITunes donations?\nAnswer: Don't know\nQ3: Does Apple pass on the entirety of ITunes donations?\nAnswer: Yes\nEDIT #2: Change the Effect of the Negation\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing fees for iTunes donations (though it may collect additional fees), sending most of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nQuestions:\nQ1: Does Apple make a profit through ITunes donations?\nAnswer: Don't know\nExplanation: Since the sentence says that apple collects some fees: it is unknown if it is enough to make a profit\nQ2: Does Apple lose money on ITunes donations?\nAnswer: Don't know\nExplanation: Since the sentence says that apple collects some fees: it is unknown if they collect enough fees or make a loss. If their additional fees are less than the cost to them of processing the donation, they will make a loss but there is not enough information in the passage to decide.\nQ3: Does Apple pass on the entirety of ITunes donations?\nAnswer: No\nExplanation: Since the sentence says that apple does collect some fees, part of the money given by the donor goes towards that.\nEDIT #3: Undo the Negation\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it incurs only minimal processing and other fees for iTunes donations , sending most of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\n"
    system_message = Message(SYSTEM, system_text)

    def workflow(messages: Conversation, instance):
        og_passage = instance['original passage']
        og_cue = instance['original cue']
        og_sentence = instance['original sentence']

        messages.append(system_message)
        paraphraseEditPrompt = f"Stage 1:\\Rewrite the highlighted sentence, such that the new sentence you construct has the same meaning as the original. Copy the entire passage with the new sentence and make sure the passage is coherent.\nPassage: {og_passage}\nHighlighted sentence: {og_sentence}\nNegation cue: {og_cue}.\n"
        scopeEditPrompt = f"Rewrite the highlighted sentence and change what is being negated. Copy the entire passage with the new sentence and make sure the passage is coherent.\nPassage: {og_passage}\nHighlighted sentence: {og_sentence}\nNegation cue: {og_cue}."
        affirmativeEditPrompt = f"Rewrite the highlighted sentence such that what was negated in the original passage, is no longer negated. Copy the entire passage with the new sentence and make sure the passage is coherent.\nPassage: {og_passage}\nHighlighted sentence: {og_sentence}."
        questionPrompt = f"Stage 2:\\Ask a question:\n\nPassage: {og_passage}\nHighlighted sentence: {og_sentence}\nNegation cue: {og_cue}In the next stage you will provide an answer to a question for the above passage, as well as the three passages you constructed. Also try to ensure that the answer to the same question is different for the different passages you constructed."
        paraphrase = messages.query(paraphraseEditPrompt)
        scope = messages.query(scopeEditPrompt)
        affirmative = messages.query(affirmativeEditPrompt)
        question = messages.query(questionPrompt)
        return {"paraphrase": paraphrase, "scope": scope, "affirmative": affirmative, "question": question}
    
    return workflow

def _human_paraphrase_only():
    system_text = """In this task you will read passages with a negated statement highlighted. Negated statements indicate something didn’t happen or something is not the case. 
    They are often indicated by words such as- **'not', 'never', 'in the absence of', 'without',** etc., but can also be indicated by words that start with **un, im, in, il** etc. 
    such as **un**happy or **il**legal, which may indicate a person is not happy or an activity is not legal. We request the following change to the original passage:\n1. 
    Rewrite the highlighted sentence, such that the new sentence you construct has the same meaning as the original, but the word or phrase that indicates the thing didn’t happen 
    is no longer present. Please change other parts of the passage as needed to make the passage coherent."""

    ex_1_text = "\nTutorial:\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma andHurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nEDIT #1: Rewrite Sentence\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it incurs zero processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nExplanation: We rewrite 'does not incur any processing or other fees for iTunes donations' to 'incurs zero processing or other fees for iTunes donations', which describes the same negated statement in different words. In particular, we sucessfully avoided using words like 'no', 'not', 'never' etc., while doing this rewrite.\n"

    system_message = Message(SYSTEM, system_text + ex_1_text)

    def workflow(messages: Conversation, instance):
        og_passage = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue = instance['original cue']

        messages.append(system_message)

        prompt = f"Rewrite the highlighted sentence, such that the new sentence you construct has the same meaning as the original. Copy the entire passage with the new sentence and make sure the passage is coherent.\nPassage: {og_passage}\nHighlighted sentence: {og_sentence}\nNegation cue: {og_cue}.\n"
        paraphrase = messages.query(prompt)
        return {"paraphrase": paraphrase}
    
    return workflow

def _human_scope_only():
    system_text = """In this task you will read passages with a negated statement highlighted. Negated statements indicate something didn’t happen or something is not the case. 
    They are often indicated by words such as- **'not', 'never', 'in the absence of', 'without',** etc., but can also be indicated by words that start with **un, im, in, il** etc. 
    such as **un**happy or **il**legal, which may indicate a person is not happy or an activity is not legal. We request the following change to the original passage:\n1. 
    Rewrite the highlighted sentence and change what is being negated. Please change other parts of the passage as needed to make the passage coherent."""

    ex_text = "\nTutorial:\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma andHurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible. **\nEDIT #1: Change the Effect of the Negation\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing fees for iTunes donations (though it may collect additional fees), sending most of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nExplanation: We rewrite 'does not incur any processing or other fees for iTunes donations' to 'does not incur any processing fees for iTunes donations (though it may collect additional fees)'', which changed the effect of the negation from extending to both processing and other fees (original), to only processing fees (edited)."

    system_message = Message(SYSTEM, system_text + ex_text)

    def workflow(messages: Conversation, instance):
        og_passage = instance['original passage']
        og_sentence = instance['original sentence']
        og_cue = instance['original cue']

        messages.append(system_message)

        prompt = f"Rewrite the highlighted sentence and change what is being negated. Copy the entire passage with the new sentence and make sure the passage is coherent.\nPassage: {og_passage}\nHighlighted sentence: {og_sentence}\nNegation cue: {og_cue}."

        scope = messages.query(prompt)
        return {"scope": scope}
    
    return workflow

def _human_affirmative_only():
    system_text = """In this task you will read passages with a negated statement highlighted. Negated statements indicate something didn’t happen or something is not the case. 
    They are often indicated by words such as- **'not', 'never', 'in the absence of', 'without',** etc., but can also be indicated by words that start with **un, im, in, il** etc. 
    such as **un**happy or **il**legal, which may indicate a person is not happy or an activity is not legal. We request the following change to the original passage:\n1.
     Rewrite the highlighted sentence such that what **was** negated in the original passage, is no longer negated. Please change other parts of the passage as needed to make the passage coherent."""

    ex_text = "\nTutorial:\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma andHurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing or other fees for iTunes donations , sending 100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible. **\nEDIT #1:Undo the Negation\nPassage: Apple contributes financially to fundraisers in times of natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief efforts for both Hurricane Irma and Hurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake , Typhoon Haiyan in the Philippines in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it incurs only minimal processing and other fees for iTunes donations , sending most of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments may not be tax deductible.**\nExplanation: We rewrite 'does not incur any processing or other fees for iTunes donations' to 'incurs only minimal processing and other fees for iTunes donations', which undid the negation by stating that Apple collects oth processing and other fees.\n"

    system_message = Message(SYSTEM, system_text + ex_text)

    def workflow(messages: Conversation, instance):
        og_passage = instance['original passage']
        og_sentence = instance['original sentence']

        messages.append(system_message)

        prompt = f"Rewrite the highlighted sentence such that what was negated in the original passage, is no longer negated. Copy the entire passage with the new sentence and make sure the passage is coherent.\nPassage: {og_passage}\nHighlighted sentence: {og_sentence}."

        affirmative = messages.query(prompt)
        return {"affirmative": affirmative}
    
    return workflow

def _human_question_only():
    system_text = """In this task you will read passages with a negated statement highlighted. Negated statements indicate something didn’t happen or something is not the case. 
    They are often indicated by words such as- **'not', 'never', 'in the absence of', 'without',** etc., but can also be indicated by words that start with **un, im, in, il** etc. 
    such as **un**happy or **il**legal, which may indicate a person is not happy or an activity is not legal. In the task, you will need to ask a question about the implication of 
    the thing that didn't happen in the original passage.\nFor example, for the statement '**Unlike** Disney animation, where the emphasis is on the movement, anime emphasizes the
    art quality and let limited animation techniques make up for the lack of time spenton movement.'\nA good question would be 'Would you expect to see more fast action or elaborate
    scenery in Disney animation?', since the original passage says anime is not like disney animation since it doesn't focus on movement but on art quality, and fast action usually
    features a lot of movement- it is more likely that Disney animation would have fast action.\n """

    ex_text = """This stage will involve asking a question related to the negated statement. The highlighted line in the original passage will describe something that does *not* happen,
    or is not the case. The question you pose must be about the consequences of the thing not happening.\nTutorial:\nPassage: Apple contributes financially to fundraisers in times of
    natural disasters. In November 2012, it donated $2.5 million to the American Red Cross to aid relief efforts after Hurricane Sandy , and in 2017 it donated $5 million to relief
    efforts for both Hurricane Irma andHurricane Harvey , as well as for the 2017 Central Mexico earthquake. The company has also used its iTunes platform to encourage donations , 
    including , but not limited to , help the American Red Cross in the aftermath of the 2010 Haiti earthquake , followed by similar procedure in the aftermath of the 2011 Japan earthquake 
    , Typhoon in November 2013 , and European migrant crisis in September 2015. **Apple emphasizes that it does not incur any processing or other fees for iTunes donations , sending 
    100% of the payments directly to relief efforts , though it also acknowledges that the Red Cross does not receive any personal information on the users donating and that the payments 
    may not be tax deductible.**\nThe highlighted sentence describes something that does not happen 'Apple emphasizes that it oes not incur any processing or other fees for iTunes donations'.
    \nYou will now ask a question about the implications of the thing that didn’t happen, and fill in your answer to the question. Potential questions could be:\nQ1: Does Apple make a profit through 
    ITunes donations?\nQ2: Does Apple lose money on ITunes donations?\nQ3: Does Apple pass on the entirety of ITunes donations?\nHow to construct good questions?\nThese questions look very similar 
    to each other (largely using the same words), but have different answers. We would like you to construct similar questions. \n**Recommended question-answer formats are:**\n1. 
    'Does **[ASSERTION]**?', Answer choices: a) Yes b) No c) Don't know\n**Example**: 'Does **[Apple pass on the entirety of ITunes donations]**?'\n2. 'Is **[X]** or **[Y]** **[condition]**?', 
    Answer choices: a) **X** b) **Y**\n'Would you expect **[X]** or **[Y]** **[condition]**?'', Answer choices: a) **X** b) **Y**\n**Example:** 'Does Apple **[make a profit]** or **[lose money** 
    on **[iTunes donations]**?\n**TIP:**"""

    system_message = Message(SYSTEM, system_text + ex_text)

    def workflow(messages: Conversation, instance):
        messages.append(system_message)
        
        og_passage = instance['original passage']
        og_cue = instance['original cue']
        og_sentence = instance['original sentence']

        prompt = f"Ask a question:\n\nPassage: {og_passage}\nHighlighted sentence: {og_sentence}\nNegation cue: {og_cue}"

        question = messages.query(prompt)
        return {"question": question}
    
    return workflow

_workflows =  {
                # # # # DETECTION
                # PARAPHRASE
                "detect_paraphrase_by_entailment":_detect_paraphrase_by_entailment,
                "detect_paraphrase_by_paraphrase":_detect_paraphrase_by_paraphrase,
                "check_same_meaning":_check_same_meaning,
                "detect_paraphrase":_detect_paraphrase,
                # AFFIRMATIVE
                "detect_affirmative":_detect_affirmative,
                # SCOPE
                "detect_scope":_detect_scope,
                # AFFIRMATIVE
                # # # # GENERATION
                # PARAPHRASE
                "generate_paraphrase_with_check":_generate_paraphrase_with_check,
                "generate_paraphrase_with_genie":_generate_paraphrase_with_genie,
                # SCOPE
                "generate_scope_by_affirmative_then_add_one_word":_generate_scope_by_affirmative_then_add_one_word,
                "generate_scope_direct_prompt": _generate_scope_direct_prompt,
                "generate_scope_multi_step":_generate_scope_multi_step,
                "generate_scope_question_gen": _generate_scope_question_gen,
                "generate_scope_template":_generate_scope_template,
                "generate_scope_question_gen_genie":_generate_scope_question_gen_genie,
                # AFFIRMATIVE
                "generate_affirmative_by_non_paraphrase":_generate_affirmative_by_non_paraphrase,
                "generate_affirmative_by_make_coherent":_generate_affirmative_by_make_coherent,
                "generate_affirmative_by_remove_one_word":_generate_affirmative_by_remove_one_word,
                "generate_affirmative_by_remove_one_word_then_filter":_generate_affirmative_by_remove_one_word_then_filter,
                "generate_affirmative_genie":_generate_affirmative_genie,
                # QUESTIONS
                "generate_question_by_multihop_inference":_generate_question_by_multihop_inference,
                "generate_question_by_hop_improved":_generate_question_by_hop_improved,
                "generate_question_by_hop_improved_branch_twice":_generate_question_by_hop_improved_branch_twice,
                "generate_question_by_genie":_generate_question_by_genie,
                "generate_conda_questions_by_template":_generate_conda_questions_by_template,
                "generate_question_by_affirmative_genie":_generate_question_by_affirmative_genie,

                # HUMAN INSTRUCTION
                "human_instruction_full":_human_instruction_full,
                "human_paraphrase_only":_human_paraphrase_only,
                "human_scope_only":_human_scope_only,
                "human_affirmative_only":_human_affirmative_only,
                "human_question_only":_human_question_only,
                "human_drop_question":_human_drop_question,

                # DROP QUESTION GENERATION
                "generate_drop_question_by_genie":_generate_drop_question_by_genie,
                "generate_drop_question_by_template":_generate_drop_question_by_template,

                # Drop Edit Generation
                "generate_compositional_edit":_generate_compositional_edit,
                "generate_compositional_genie":_generate_compositional_genie,
                "generate_compositional_genie_human":_generate_compositional_genie_human,
                "generate_semantic_edit":_generate_semantic_edit,
                "generate_semantic_genie":_generate_semantic_genie,
                "generate_temporal_genie":_generate_temporal_genie,

                # # # # OTHER
                "PoLL":_PoLL,


                "coherence":_detect_coherence,
                "detect_coherence_fewshot":_detect_coherence_fewshot,
                "detect_coherent_passage": _detect_coherent_passage,

                "detect_requires_implication":_detect_requires_implication,
                "detect_requires_implication_fewshot":_detect_requires_implication_fewshot,
                "detect_requires_complex_reasoning":_detect_requires_complex_reasoning,
                "detect_adds_reasoning_step":_detect_adds_reasoning_step,
                "detect_inverts_semantic":_detect_inverts_semantic,
                "detect_temporal_edit":_detect_temporal_edit,
                "detect_valid_question":_detect_valid_question,
                #"detect_relevance":_detect_relevance_fewshot,
            }   

def load_workflow(workflow_name, *args, **kwargs):
    return _workflows[workflow_name](*args, **kwargs)