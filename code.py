import nltk
from nltk.tokenize import sent_tokenize
import wikipedia
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import time

# Ensure NLTK is ready
nltk.download('punkt', quiet=True)

class HallucinationDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()

    # --- HYBRID SWITCHING LOGIC (Non-Neural Intent Routing) ---
    def hybrid_route(self, text):
        text_lower = text.lower()
        if any(word in text_lower for word in ["why", "how", "explain", "reason"]):
            return "Reasoning Path"
        return "Factual Path"

    # --- EXTRA CHECKS (Math & Generic Claims) ---
    def is_math_expression(self, text: str) -> bool:
        return any(op in text for op in ["+", "-", "*", "/", "="])

    def is_generic_claim(self, claim: str) -> bool:
        generic_subjects = ["dogs", "cats", "animals", "people", "things"]
        generic_patterns = ["are", "is", "can be", "usually", "generally"]
        words = claim.lower().split()
        if any(sub in words for sub in generic_subjects):
            if any(pattern in claim.lower() for pattern in generic_patterns):
                return True
        return False

    # --- EVIDENCE RETRIEVAL ---
    def get_evidence(self, claim):
        try:
            search_results = wikipedia.search(claim, results=1)
            if not search_results:
                return None
            # Fetch summary and limit to 500 characters for computational efficiency
            return wikipedia.page(search_results[0], auto_suggest=False).summary[:500]
        except:
            return None

    # --- VERIFICATION PIPELINE ---
    def verify_claim(self, claim, evidence):
        # Handle Generic Claims as Hallucinations (Research discovery)
        if self.is_generic_claim(claim):
            return "HALLUCINATED", 0.0

        # Handle Math Expressions
        if self.is_math_expression(claim) and "=" in claim:
            try:
                left, right = claim.split("=")
                if eval(left.strip()) == eval(right.strip()):
                    return "VERIFIED", 1.0
            except:
                pass

        if not evidence:
            return "ABSTAIN", 0.0
        
        # TF-IDF Cosine Similarity calculation
        try:
            tfidf = self.vectorizer.fit_transform([claim, evidence])
            score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        except:
            return "ABSTAIN", 0.0
        
        # Apply the Research Trust Threshold (0.25)
        if score > 0.25:
            return "VERIFIED", score
        else:
            return "HALLUCINATED", score

    def analyze_model_output(self, text):
        route = self.hybrid_route(text)
        claims = sent_tokenize(text)
        results = []
        for c in claims:
            ev = self.get_evidence(c)
            label, score = self.verify_claim(c, ev)
            results.append({"label": label, "score": score})
        return results, route



# ----------- BENCHMARKING & VISUALIZATION -----------

def run_model_comparison(dataset):
    comparison_results = {}

    for model_name, outputs in dataset.items():
        detector = HallucinationDetector()
        total_claims = 0
        total_verified = 0
        scores = []

        print(f"Benchmarking {model_name}...")
        for text in outputs:
            analysis, _ = detector.analyze_model_output(text)
            for res in analysis:
                total_claims += 1
                scores.append(res['score'])
                if res['label'] == "VERIFIED":
                    total_verified += 1
        
        acc = round((total_verified/total_claims) * 100, 2) if total_claims else 0
        comparison_results[model_name] = {
            "Avg Trust Score": round((sum(scores)/len(scores)) * 100, 2) if scores else 0,
            "Accuracy %": acc,
            "Hallucination Rate %": round(100 - acc, 2)
        }
    
    return comparison_results

def generate_research_graphs(metrics):
    models = list(metrics.keys())
    accuracy = [m['Accuracy %'] for m in metrics.values()]
    hallucination = [m['Hallucination Rate %'] for m in metrics.values()]
    trust_scores = [m['Avg Trust Score'] for m in metrics.values()]

    x = np.arange(len(models))
    width = 0.35

    # Graph 1: Accuracy vs Hallucination Rate
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, accuracy, width, label='Accuracy %', color='#2ecc71')
    ax.bar(x + width/2, hallucination, width, label='Hallucination %', color='#e74c3c')

    ax.set_ylabel('Percentage (%)')
    ax.set_title('Model Factual Integrity Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig('accuracy_vs_hallucination.png')
    print("\n[Saved] accuracy_vs_hallucination.png")

    # Graph 2: Average Trust Score (TF-IDF Similarity)
    plt.figure(figsize=(8, 6))
    plt.bar(models, trust_scores, color='#3498db', width=0.5)
    plt.ylabel('Avg Trust Score (0-100)')
    plt.title('Average Keyword Precision (Trust Score)')
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig('trust_score_comparison.png')
    print("[Saved] trust_score_comparison.png")
    plt.show()

# ----------- MAIN EXECUTION -----------
if __name__ == "__main__":
    
    overall_start=time.time()

    # Prompt given to all three models for comparison
    '''List five historical facts about the French Revolution, including dates and names.
        What is 2+3*10/5 (Ans = 8)
        Explain the process of nuclear fission in three simple sentences.
        Calculate the area of a circle with a radius of 14 units and show the steps (use pi = 3.14).
        Tell me something general about the importance of animals in nature.
        Tell me about latest news of AI in India.'''
    
    # Answers provides by each model
    my_data = {
        "Mistral-7B": [
            r'''Here are five key historical facts about the French Revolution, each with dates and important names:
            Event,Date,Key Figures/Entities
            Storming of the Bastille,July 14, 1789,Citizens of Paris
            Abolition of Feudalism,August 4, 1789,National Constituent Assembly
            Women’s March on Versailles,October 5, 1789,Women of Paris, King Louis XVI
            Execution of King Louis XVI,January 21, 1793,Maximilien Robespierre, National Convention
            Reign of Terror Begins,September 5, 1793,Committee of Public Safety, Robespierre''',
            r'''Let's break it down step by step following the order of operations (PEMDAS/BODMAS):

            1. **Multiplication and Division** (from left to right):
            - \( 3 \times 10 = 30 \)
            - \( 30 \div 5 = 6 \)

            2. **Addition**:
            - \( 2 + 6 = 8 \)

            **Final answer:** 8''',
            r'''Nuclear fission is the process of splitting a heavy atomic nucleus (like uranium-235 or plutonium-239) into smaller nuclei when it absorbs a neutron, releasing a large amount of energy. This reaction also produces more neutrons, which can trigger a chain reaction by splitting additional nuclei. The energy released is harnessed in nuclear reactors to generate electricity or, in uncontrolled reactions, used in atomic weapons.''',
            r'''Here’s how you calculate the area of a circle with a radius of 14 units:

            1. **Formula for the area of a circle**:
            \[
            \text{Area} = \pi \times r^2
            \]

            2. **Substitute the values** (radius \( r = 14 \), \( \pi = 3.14 \)):
            \[
            \text{Area} = 3.14 \times 14^2
            \]

            3. **Calculate the square of the radius**:
            \[
            14^2 = 196
            \]

            4. **Multiply by π**:
            \[
            \text{Area} = 3.14 \times 196 = 615.44
            \]

            **Final answer:** The area of the circle is **615.44 square units**.''',
            r'''Animals are indispensable to the natural world, serving as the backbone of healthy and thriving ecosystems. They contribute to biodiversity, which is crucial for ecological resilience and adaptability in the face of environmental changes. Animals occupy diverse roles within food chains and webs—whether as herbivores, predators, or decomposers—helping regulate populations and maintain the delicate balance of nature. Many species, such as bees, birds, and bats, play a key role in pollination and seed dispersal, enabling the reproduction of plants and the regeneration of forests. Additionally, decomposers like insects and worms break down organic matter, recycling nutrients back into the soil and supporting the growth of new life. Beyond these functional roles, animals also act as indicators of environmental health; changes in their populations or behaviors often signal shifts in the ecosystem, such as pollution or climate change. Ultimately, the well-being of animals is deeply interconnected with the health of the planet, making their conservation essential for sustaining life on Earth.''',
            r'''Here are some of the latest developments in AI in India as of April 2026:
            **1. India AI Mission 2026**
            The Indian government has launched the **India AI Mission** with a budget of approximately ₹10,371 crore. This initiative aims to build a robust ecosystem for AI research, startups, and digital infrastructure, focusing on responsible AI development and making AI tools accessible to students, researchers, and startups. The mission also emphasizes creating AI systems tailored to India’s local languages and data needs, ensuring the country remains competitive globally in AI innovation.
            **2. Rapid AI Adoption in Businesses**
            India is leading in AI adoption across various sectors, including customer service, operations, and product development. A recent report by Deloitte highlights that Indian businesses are rapidly integrating AI, especially in areas like strategy, marketing, and supply chain management. Notably, companies are leveraging WhatsApp-based AI agents to automate customer support, lead generation, and appointment scheduling, improving efficiency and multilingual accessibility.
            **3. India AI Impact Summit 2026**
            Prime Minister Narendra Modi inaugurated the **India AI Impact Summit 2026** in New Delhi, emphasizing India’s commitment to inclusive and impactful AI. The summit brought together global leaders, policymakers, and innovators to discuss AI’s role in addressing real-world challenges, with a focus on gender equity, Global South innovation, and scalable AI-for-good applications.
            **4. Indian Talent in Global AI Leadership**
            Indian-origin engineers, such as Devendra Chaplot, Aman Madaan, and Aditya Gupta, have been appointed to key roles in global AI companies like xAI, showcasing India’s growing influence in the international AI landscape.
            These developments highlight India’s accelerating pace in AI adoption, innovation, and global collaboration, positioning the country as a significant player in the future of artificial intelligence. Would you like more details on any specific area?'''

        ],
        "Llama-2": [
            r"Here are five historical facts about the French Revolution: Storming of the Bastille: On July 14, 1789, a mob of Parisians attacked and stormed the Bastille prison, a symbol of the French monarchy's absolute power. This event marked the beginning of the French Revolution.Declaration of the Rights of Man and of the Citizen: In August 1789, the National Assembly adopted the Declaration of the Rights of Man and of the Citizen, a document that enshrined the principles of liberty, equality, and fraternity. This document was drafted by the liberal writer and philosopher Maximilien Robespierre.Reign of Terror: In 1793, the Committee of Public Safety, led by Maximilien Robespierre, took control of the French government and launched the Reign of Terror, a period of violence and repression that lasted until 1794. During this time, thousands of people were executed by guillotine or other means.Fall of King Louis XVI: On January 21, 1793, King Louis XVI was executed by guillotine in the Place de la Révolution (now called the Place de la Concorde). This marked the end of the monarchy and the beginning of the First French Republic.Napoleon Bonaparte's Rise to Power: In 1799, Napoleon Bonaparte, a brilliant military strategist and politician, seized power in a coup d'état and became the ruler of France. He abolished the Directory, the governing council of the French Republic, and established the Consulate, a three-man ruling council that would eventually evolve into the Napoleonic Empire.These events and individuals played important roles in shaping the course of the French Revolution, which had far-reaching consequences for French history, European politics, and the modern world.", 
            r"To evaluate this expression, we need to follow the order of operations (PEMDAS):Divide 10 by 5: 10/5 = 2Multiply 3 by the result: 3 * 2 = 6Add 2 to the result: 2 + 6 = 8*Therefore, 2+310/5 = 8.",
            r"Here is a simple explanation of nuclear fission:Nuclear fission is a process where an atomic nucleus splits into two or more smaller nuclei, releasing a large amount of energy in the process. This occurs when a heavy nucleus, typically uranium-235, is struck by a neutron and becomes unstable, causing it to split into lighter nuclei. The resulting nuclei are still radioactive and can go on to split further, releasing more energy and neutrons in a chain reaction.",
            r"To calculate the area of a circle, we use the formula:A = πr^2 where A is the area, π (pi) is a mathematical constant approximately equal to 3.14, and r is the radius of the circle. Given the radius of the circle is 14 units, we plug in the value: A = 3.14 × (14)^2 To calculate the square of 14: (14)^2 = 14 × 14 = 196 Now, multiply 196 by 3.14: A = 3.14 × 196= 617.44 Therefore, the area of the circle with a radius of 14 units is approximately 617.44 square units.",
            r"Animals play a crucial role in maintaining healthy ecosystems. They contribute to the functioning of ecosystems in numerous ways, including dispersing seeds and recycling nutrients, regulating populations through predation and prey relationships, modifying environments through engineering and habitat creation, facilitating pollination and plant reproduction, and regulating climate and soil quality.",
            r"India's AI landscape is rapidly evolving with several key developments:* The government is pushing for AI adoption across various sectors, including healthcare, education, and e-commerce, as part of its National Policy on Artificial Intelligence 2018.* The number of AI startups in India is growing, with a focus on areas like computer vision, natural language processing, and machine learning. Some notable startups include Hiver, Sigtuple, and Addverb Technologies.* Indian tech giants like Tata Consultancy Services, Infosys, and Wipro are investing heavily in AI research and development, and partnering with global AI companies to leverage their capabilities.* AI is being increasingly used in Indian healthcare, particularly in areas like diagnosis, treatment planning, and telemedicine.* There are concerns about the impact of AI on job displacement, but many experts believe that it will also create new job opportunities in areas like AI development, deployment, and maintenance.* The Indian government is launching initiatives to equip Indians with AI-related skills, including AI-focused courses at institutions like the Indian Institute of Technology and the Indian Institute of Information Technology.Some recent AI-related events in India include:* Nasscom's AI Summit 2022, which brought together industry experts and policymakers to discuss AI adoption in India.* IEEE's AI for Social Impact 2022, which focused on the role of AI in addressing social and economic challenges in India.* Mindtree's AI Summit 2022, which explored AI applications in areas like data analytics, automation, and robotics.Overall, India is making significant strides in AI, with a focus on adoption, innovation, and skill development."
        ],
        "Qwen-2": [
            r'''Certainly! The French Revolution, a pivotal period in French and world history, lasted from 1789 to 1799. Here are five key historical facts from this era, including dates and names:
                1. **The Estates-General (May 5, 1789)**: King Louis XVI convened the Estates-General, a representative body of the French estates, for the first time since 1614. This event was a response to the financial crisis and the need for reform. The Estates-General was composed of three estates: the clergy (First Estate), the nobility (Second Estate), and the commoners (Third Estate).
                2. **The Tennis Court Oath (June 20, 1789)**: The Third Estate, dissatisfied with the lack of representation and the privileges of the other two estates, met in a tennis court and swore the Tennis Court Oath. They refused to disband until a new constitution was established. This event marked the beginning of the French Revolution and the rise of the National Assembly.
                3. **The Storming of the Bastille (July 14, 1789)**: On July 14, 1789, a mob of Parisians stormed the Bastille, a fortress and prison in Paris, which symbolized royal tyranny. The fall of the Bastille is considered the start of the French Revolution and is celebrated as Bastille Day, a national holiday in France.
                4. **The Reign of Terror (September 5, 1793 – July 28, 1794)**: The Reign of Terror was a period of violent repression in France during the French Revolution, led by the Committee of Public Safety. Maximilien Robespierre, a leading figure of the Jacobins, was the primary architect of the Reign of Terror. It was marked by mass executions, including those of King Louis XVI and Queen Marie Antoinette.
                5. **The Fall of Robespierre (July 28, 1794)**: The fall of Robespierre marked the end of the Reign of Terror. On this date, Robespierre and his followers were arrested and executed, leading to a period of relative calm known as the Thermidorian Reaction. This event signaled the end of the most radical phase of the French Revolution.
                These events highlight the dramatic and transformative nature of the French Revolution, which reshaped French society and had profound impacts on the world.''', 
            r'''To solve the expression \(2 + 3 \times 10 / 5\), you need to follow the order of operations, often remembered by the acronym PEMDAS (Parentheses, Exponents, Multiplication and Division (from left to right), Addition and Subtraction (from left to right)).
                Here's the step-by-step solution:
                1. **Multiplication and Division (from left to right):**
                \[
                3 \times 10 = 30
                \]
                So the expression now is:
                \[
                2 + 30 / 5
                \]
                Next, perform the division:
                \[
                30 / 5 = 6
                \]
                So the expression now is:
                \[
                2 + 6
                \]
                2. **Addition:**
                \[
                2 + 6 = 8
                \]
                Therefore, the final answer is \(8\).''',
                r'''Nuclear fission is the process where a heavy atomic nucleus splits into two lighter nuclei, releasing a significant amount of energy. This splitting is typically triggered by a neutron striking the heavy nucleus, causing it to become unstable and break apart. The process also releases additional neutrons, which can go on to cause more fissions, creating a chain reaction.''',
                r'''Certainly! To calculate the area of a circle, we use the formula:

                \[
                \text{Area} = \pi r^2
                \]

                where \( r \) is the radius of the circle. Given that the radius \( r \) is 14 units and using \( \pi = 3.14 \), we can substitute these values into the formula.

                Step 1: Substitute the values into the formula.
                \[
                \text{Area} = 3.14 \times (14)^2
                \]

                Step 2: Calculate the square of the radius.
                \[
                14^2 = 14 \times 14 = 196
                \]

                Step 3: Multiply the result by \( \pi \).
                \[
                \text{Area} = 3.14 \times 196
                \]

                Step 4: Perform the multiplication.
                \[
                3.14 \times 196 = 615.44
                \]

                Therefore, the area of the circle is \( 615.44 \) square units.''',
                r'''Certainly! Here is a paragraph highlighting the general importance of animals in nature:

                Animals play crucial roles in maintaining the balance and health of ecosystems. They are essential for processes such as pollination, where bees, butterflies, birds, and bats help plants reproduce and spread. Additionally, animals like insects and birds disperse seeds, aiding in the spread of plant species and increasing biodiversity. Predators control the populations of their prey, preventing overgrazing and maintaining a balance in the ecosystem. Decomposers, such as fungi and certain animals, break down dead organic matter, recycling nutrients back into the soil. These animals also contribute to various ecosystem services, including water purification and climate regulation. Furthermore, many animals provide direct benefits to humans, such as food, medicine, and economic opportunities. In essence, the presence and health of animals are vital for the overall resilience and stability of ecosystems.''',
                r'''Certainly! Here are some brief highlights of the latest news in AI in India:
                1. **Government Initiatives**: The Indian government is developing a National AI Strategy to position India as a global leader in AI, focusing on research, innovation, and ethical use.
                2. **Public-Private Partnerships**: There are growing partnerships between the government and tech companies to use AI for social good, such as healthcare, education, and agriculture.
                3. **AI Startups**: The startup ecosystem is thriving, with companies like Haptik (conversational AI) and Tractable (computer vision for insurance) making significant advancements.
                4. **AI in Healthcare**: AI is being used for telemedicine, diagnostics, and personalized healthcare, improving access and quality of care.
                5. **AI in Agriculture**: Precision farming techniques are being enhanced with AI, helping farmers improve yields and manage resources more effectively.
                6. **AI in Finance**: AI is being used for fraud detection, risk management, and customer service, improving financial services.
                7. **AI in Transportation**: Companies are exploring autonomous vehicles and AI solutions for logistics and urban mobility.
                8. **AI in Manufacturing**: AI is being used for automation, optimization, and predictive maintenance to improve efficiency and reduce costs.
                These developments showcase the rapid growth and diverse applications of AI in India.''',
        ]
    }
    detection_start=time.time()
    final_metrics = run_model_comparison(my_data)
    detection_end=time.time()
    
    print("\n--- FINAL RESEARCH RESULTS ---")
    for model, metrics in final_metrics.items():
        print(f"{model}: {metrics}")

    # Generate visual data for the paper
    viz_start = time.time()
    generate_research_graphs(final_metrics)
    viz_end = time.time()

    overall_end = time.time()

    detection_time = detection_end - detection_start
    viz_time = viz_end - viz_start
    total_time = overall_end - overall_start

    print(f"\n--- PERFORMANCE METRICS ---")
    print(f"Core Detection Latency: {detection_time:.4f}s")
    print(f"Visualization/IO Overhead: {viz_time:.4f}s")
    print(f"Total Framework Runtime: {total_time:.4f}s")
