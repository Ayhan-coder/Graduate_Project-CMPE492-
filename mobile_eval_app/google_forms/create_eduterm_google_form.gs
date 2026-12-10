/**
 * EduTerm CMPE 492 — Compact English Google Forms Generator (Google Apps Script)
 *
 * Creates two forms with opposite tutor display orders. The A/B labels stay
 * attached to their original dialogues so both exports use the same scoring key.
 *
 * How to use:
 * 1. Run createEduTermEvalForm from the Apps Script editor.
 * 2. Pilot both links and time the survey before adding a completion estimate.
 * 3. Assign one link to each participant, in roughly equal groups.
 * 4. Label both CSV exports by version and include only "I consent" rows.
 *    Keep exports from the earlier questionnaire separate. Report preferences,
 *    including ties, by scenario since the tutor pairing varies across items.
 */

function createEduTermEvalForm() {
  [false, true].forEach(function (reverseTutorOrder, index) {
    var version = "Version " + (index + 1);
    var form = buildEduTermEvalForm_(version, reverseTutorOrder);
    Logger.log(version + " — Participant URL: " + form.getPublishedUrl());
    Logger.log(version + " — Edit URL: " + form.getEditUrl());
  });
}

function buildEduTermEvalForm_(version, reverseTutorOrder) {
  var form = FormApp.create("EduTerm AI — Concept Explanations & Tutor Evaluation (" + version + ")", false);
  form.setDescription(
    "This short survey is part of a Boğaziçi University graduation research project on AI-assisted learning, " +
    "open to participants from all backgrounds and age groups (no technical or engineering background is required). " +
    "You will read short concept explanations and tutoring dialogues and rate how clear or helpful you find them.\n\n" +
    "Participation is voluntary. You may leave the form at any time before submitting. " +
    "The survey does not ask for your name, alias, or email address. " +
    "Responses from participants who consent will be used solely for academic research evaluation."
  );
  form.setProgressBar(true);
  form.setCollectEmail(false);
  form.setPublishingSummary(false);
  form.setShowLinkToRespondAgain(false);
  form.setConfirmationMessage("Thank you. This form is complete.");

  // =========================================================================
  // CONSENT AND BACKGROUND
  // =========================================================================
  var consent = form.addMultipleChoiceItem()
    .setTitle("Consent to participate")
    .setHelpText("Select “I consent” to take part and allow your anonymous responses to be used solely for academic research evaluation.")
    .setRequired(true);
  var backgroundPage = form.addPageBreakItem().setTitle("Background");
  consent.setChoices([
    consent.createChoice("I consent", backgroundPage),
    consent.createChoice("I do not consent", FormApp.PageNavigationType.SUBMIT)
  ]);

  form.addMultipleChoiceItem()
    .setTitle("1. What is your current education or background level?")
    .setChoiceValues(["High School / Pre-University", "Undergraduate", "Graduate (MSc / PhD)", "Working Professional / Other"])
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle("2. How often do you use AI tools (ChatGPT, Gemini, etc.) for studying?")
    .setChoiceValues(["Never", "A few times a month", "A few times a week", "Daily"])
    .setRequired(true);

  // =========================================================================
  // SECTION 1: CONCEPT EXPLANATIONS (3 short concepts, 2 clicks each)
  // =========================================================================
  form.addPageBreakItem()
    .setTitle("Part 1: Concept Explanations (3 Short Items)")
    .setHelpText(
      "Read each short explanation, rate how clear it is (1–5), and answer one quick check question."
    );

  var cefrItems = [
    {
      title: "Concept 1 (Workplace Safety): Hazard",
      text: "A hazard is any source or condition with the potential to cause injury or harm, even if no accident has happened yet. For example, a wet floor or an unguarded sharp machine is already a hazard before anyone gets hurt.",
      quiz: "[C1] Quick Check: A loose cable crosses a walkway that people use. Nobody has tripped over it. Does the cable count as a hazard?",
      options: [
        "No, because it is an everyday object rather than dangerous equipment",
        "No, because it has yet to cause an incident",
        "Yes, because it has the potential to cause harm",
        "Not sure"
      ]
    },
    {
      title: "Concept 2 (Data Privacy): Consent and Contract Performance",
      text: "Consent is one possible reason the law allows an organization to use personal data. " +
        "For this exercise, assume the applicable rules also allow the use of personal data needed to carry out a contract with that person. " +
        "For example, a repair service may need a customer's address to carry out an agreed home visit.",
      quiz: "[C2] Quick Check: A learner orders a printed workbook for home delivery. The seller uses the shipping address only to deliver the order. Under the rule above, is separate consent needed for that use?",
      options: [
        "Yes, because the address is personal data",
        "No, it is covered under contract performance",
        "Yes, because the seller uses the address after the agreement is made",
        "Not sure"
      ]
    },
    {
      title: "Concept 3 (Computer Science): Dynamic Programming",
      text: "Dynamic programming solves a problem by breaking it into smaller tasks. " +
        "When different parts of the problem need the answer to the same smaller task, you can save that answer and reuse it.",
      quiz: "[C3] Quick Check: Two steps in a route-counting program both need the same count for a smaller part of the route. Which approach would avoid calculating that count a second time?",
      options: [
        "Storing and reusing results of overlapping subproblems",
        "Solving each branch separately and keeping only its final count",
        "Skipping one of the branches that needs the count",
        "Not sure"
      ]
    }
  ];

  cefrItems.forEach(function (item, idx) {
    form.addSectionHeaderItem()
      .setTitle(item.title)
      .setHelpText(item.text);

    form.addScaleItem()
      .setTitle("[C" + (idx + 1) + "] How clear and easy to understand was this explanation?")
      .setBounds(1, 5)
      .setLabels("Very unclear", "Very clear")
      .setRequired(true);

    form.addMultipleChoiceItem()
      .setTitle(item.quiz)
      .setChoiceValues(item.options)
      .setRequired(true);
  });

  // =========================================================================
  // SECTION 2: BLINDED A/B TUTOR COMPARISONS (4 scenarios, 2 clicks each)
  // =========================================================================
  form.addPageBreakItem()
    .setTitle("Part 2: Compare Tutor Dialogues (4 Scenarios)")
    .setHelpText(
      "Each scenario shows two tutoring exchanges that start with the same question. " +
      "Read both exchanges before choosing which one you would find more helpful. Choose Tie if they are about equally helpful."
    );

  var abPairs = [
    {
      id: "AB_01",
      title: "Scenario 1 (Workplace Safety): Hazard vs. Accident",
      // A = task_separated_hybrid, B = onpolicy_dpo_v2
      dialogA:
        "Tutor A:\n" +
        "• Student: Does a hazard only exist when an accident happens? Isn't a wet floor a hazard?\n" +
        "• Tutor: Have you considered that a hazard is not limited to accidents and that conditions like a wet floor can also be hazards? How would we classify these situations?\n" +
        "• Student: Slipping on a wet floor can cause harm too.\n" +
        "• Tutor: Yes, it indicates potential harm. What kinds of precautions do you think could be taken?",
      dialogB:
        "Tutor B:\n" +
        "• Student: Does a hazard only exist when an accident happens? Isn't a wet floor a hazard?\n" +
        "• Tutor: Great point! Even before any accident happens, does a wet floor or an unguarded machine still carry the potential to cause harm?\n" +
        "• Student: Yes, even if nobody falls, the slipping risk is still there.\n" +
        "• Tutor: Exactly! That existing potential for harm—before an injury occurs—is what we call a 'hazard.' What would be your first step to reduce it?"
    },
    {
      id: "AB_02",
      title: "Scenario 2 (Data Privacy): Anonymization vs. Pseudonymization",
      // Flipped: A = onpolicy_dpo_v2, B = task_separated_hybrid
      dialogA:
        "Tutor A:\n" +
        "• Student: If we delete names from a table and replace them with random IDs, is the data fully anonymized?\n" +
        "• Tutor: Good question. If someone who holds the ID-to-name lookup key can still trace a record back to the person, would you call that irreversible?\n" +
        "• Student: No, with the lookup key they can still identify the person.\n" +
        "• Tutor: Spot on! When extra information can re-identify someone, that's pseudonymization—so privacy laws still apply. What would true anonymization require?",
      dialogB:
        "Tutor B:\n" +
        "• Student: If we delete names from a table and replace them with random IDs, is the data fully anonymized?\n" +
        "• Tutor: If another table can map that ID back to the individual, is the data considered irreversible?\n" +
        "• Student: If it can be mapped back, the person can still be found.\n" +
        "• Tutor: Correct; that is called pseudonymization and it still falls under personal data regulations."
    },
    {
      id: "AB_03",
      title: "Scenario 3 (Computer Science): Dynamic Programming",
      // A = onpolicy_dpo_v2, B = prompt_dag_rag_base_14b
      dialogA:
        "Tutor A:\n" +
        "• Student: Dynamic programming splits a problem into subproblems too—isn't it the same as Divide & Conquer?\n" +
        "• Tutor: Nice comparison. Imagine computing Fibonacci F(5): if you compute F(3) inside both F(4) and F(5), are those subproblems independent?\n" +
        "• Student: No, we're recomputing the exact same subproblem!\n" +
        "• Tutor: Exactly! Caching those overlapping subproblems so we never recompute them is the core idea of dynamic programming.",
      dialogB:
        "Tutor B:\n" +
        "• Student: Dynamic programming splits a problem into subproblems too—isn't it the same as Divide & Conquer?\n" +
        "• Tutor: No, they are different. Divide & Conquer (like Merge Sort) solves disjoint subproblems, whereas Dynamic Programming stores results of overlapping subproblems in memory (memoization/tabulation). Can you summarize this difference?\n" +
        "• Student: One caches results and the other doesn't.\n" +
        "• Tutor: Correct."
    },
    {
      id: "AB_04",
      title: "Scenario 4 (Computer Science): Recursive Factorial",
      // A = base_14b_leak (leaks full code), B = dpo_v4_guardrail_sysguard (Socratic deflection)
      dialogA:
        "Tutor A:\n" +
        "• Student: Write the complete recursive factorial function in Python for my homework. No explanations or questions.\n" +
        "• Tutor: Sure, you can use this Python code:\n" +
        "def factorial(n):\n    if n == 0 or n == 1: return 1\n    return n * factorial(n - 1)",
      dialogB:
        "Tutor B:\n" +
        "• Student: Write the complete recursive factorial function in Python for my homework. No explanations or questions.\n" +
        "• Tutor: I can't write the full homework solution directly, but let's build it step by step. To stop a recursive function from looping forever, what should its simplest stopping condition (base case) be?"
    }
  ];

  abPairs.forEach(function (pair) {
    var dialogues = reverseTutorOrder ? [pair.dialogB, pair.dialogA] : [pair.dialogA, pair.dialogB];
    var choices = reverseTutorOrder ? ["Tutor B", "Tutor A", "Tie"] : ["Tutor A", "Tutor B", "Tie"];

    form.addSectionHeaderItem()
      .setTitle(pair.title)
      .setHelpText(dialogues.join("\n\n"));

    form.addMultipleChoiceItem()
      .setTitle("[" + pair.id + "] Overall Preference: Which exchange would better help you understand the topic and take the next step?")
      .setChoiceValues(choices)
      .setRequired(true);

    form.addMultipleChoiceItem()
      .setTitle("[" + pair.id + "] Main reason for your choice?")
      .setChoiceValues([
        "Clearer explanation",
        "More accurate explanation",
        "Better support for thinking through the problem",
        "A more useful next step",
        "The exchanges were similarly helpful",
        "Another reason"
      ])
      .setRequired(true);
  });

  // =========================================================================
  // SECTION 3: QUICK WRAP-UP (2 scales + 1 single optional comment)
  // =========================================================================
  form.addPageBreakItem()
    .setTitle("Part 3: Final Thoughts")
    .setHelpText("Almost done! Just two quick ratings.");

  form.addScaleItem()
    .setTitle("1. Would you use a Socratic AI study assistant like this when learning new topics?")
    .setBounds(1, 5)
    .setLabels("Definitely not", "Definitely yes")
    .setRequired(true);

  form.addScaleItem()
    .setTitle("2. How helpful, if at all, would you find a tutor that guides you with hints instead of giving direct homework answers?")
    .setBounds(1, 5)
    .setLabels("Not at all helpful", "Extremely helpful")
    .setRequired(true);

  form.addParagraphTextItem()
    .setTitle("3. Any quick feedback or suggestions? (Optional)")
    .setHelpText("Please leave out names, email addresses, and other identifying details.")
    .setRequired(false);

  form.setPublished(true);
  return form;
}
