"""
Telecom Customer Service Test Dataset
100 queries across 6 emotion categories with ground truth labels.
"""

TELECOM_KNOWLEDGE_BASE = [
    {
        "id": "plan_basic",
        "topic": "plans",
        "content": "Basic Plan: Rs 199/month. Includes 1.5GB daily data, unlimited local/STD calls, 100 SMS/day. Validity: 28 days. No OTT subscriptions included. Ideal for light users."
    },
    {
        "id": "plan_standard",
        "topic": "plans",
        "content": "Standard Plan: Rs 399/month. Includes 2GB daily data, unlimited calls (local + STD + roaming incoming), 100 SMS/day, free JioTV and JioCinema access. Validity: 28 days."
    },
    {
        "id": "plan_premium",
        "topic": "plans",
        "content": "Premium Plan: Rs 799/month. Includes 3GB daily data (unused rolls over), unlimited calls everywhere, 100 SMS/day, Netflix Basic, Amazon Prime Video Mobile, Disney+ Hotstar. 5G access included. Validity: 28 days."
    },
    {
        "id": "plan_family",
        "topic": "plans",
        "content": "Family Plan: Rs 1199/month for up to 4 connections. Each member gets 2GB daily data, unlimited calls. Shared 50GB bonus data pool. Includes Netflix Basic for primary number. Validity: 28 days."
    },
    {
        "id": "plan_data_addon",
        "topic": "plans",
        "content": "Data Add-on Packs: 1GB for Rs 19 (1 day), 6GB for Rs 98 (7 days), 12GB for Rs 181 (14 days). Add-on data is used first before daily quota. Can be purchased via app or USSD *121#."
    },
    {
        "id": "billing_cycle",
        "topic": "billing",
        "content": "Billing cycle is 28 days from activation date. Auto-renewal is enabled by default. Bills are generated 3 days before renewal. Payment methods: UPI, credit/debit card, net banking, wallet. Late payment attracts Rs 25 fee after 3-day grace period."
    },
    {
        "id": "billing_dispute",
        "topic": "billing",
        "content": "To dispute a charge: (1) Check itemized bill in the app under My Bills section, (2) If discrepancy found, raise a complaint via app or call 198, (3) Dispute resolution takes 3-7 business days, (4) If valid, refund is credited to account balance within 48 hours."
    },
    {
        "id": "billing_payment",
        "topic": "billing",
        "content": "Payment options: UPI (instant), credit/debit card (instant), net banking (up to 2 hours), auto-pay via bank mandate. For failed payments, retry after 30 minutes. If payment deducted but not reflected, wait 24 hours for auto-reconciliation or contact support with transaction ID."
    },
    {
        "id": "roaming_domestic",
        "topic": "roaming",
        "content": "Domestic roaming: Incoming calls are free on Standard and Premium plans. Outgoing calls charged at home rates. Data works at same speed. SMS rates unchanged. No activation needed for domestic roaming."
    },
    {
        "id": "roaming_international",
        "topic": "roaming",
        "content": "International roaming: Must be activated 24 hours before travel via app or *130#. International Roaming Pack: Rs 599/day (500MB data, 30 min calls, 25 SMS) available for 50+ countries. Without pack: data Rs 3/MB, calls Rs 15/min incoming, Rs 25/min outgoing."
    },
    {
        "id": "roaming_countries",
        "topic": "roaming",
        "content": "International roaming supported in 180+ countries. Partner networks auto-selected for best coverage. Manual network selection available in phone settings. Countries with IR pack: USA, UK, UAE, Singapore, Thailand, Malaysia, Australia, Canada, Germany, France, Japan, South Korea, and 38 more."
    },
    {
        "id": "network_slow",
        "topic": "network",
        "content": "Slow internet troubleshooting: (1) Check if daily data limit exceeded - speed reduces to 64kbps after quota, (2) Toggle airplane mode on/off, (3) Reset network settings, (4) Check for network outage in your area via app, (5) Ensure 4G/5G is enabled in phone settings. If issue persists, call 198 for tower-level diagnosis."
    },
    {
        "id": "network_coverage",
        "topic": "network",
        "content": "Network coverage: 4G available in 99% of urban areas and 85% of rural areas. 5G currently live in 700+ cities. Coverage map available at website/app. Indoor coverage may vary - use Wi-Fi calling for seamless connectivity. Report dead zones via app for priority tower upgrades."
    },
    {
        "id": "network_calls",
        "topic": "network",
        "content": "Call drop troubleshooting: (1) Check signal strength indicator, (2) Move to open area if indoors, (3) Enable VoLTE in phone settings for better call quality, (4) Restart phone, (5) Check if issue is location-specific or persistent. Report repeated drops via app with location for network team investigation."
    },
    {
        "id": "network_5g",
        "topic": "network",
        "content": "5G access: Available on Premium plan and above. Phone must be 5G-capable. 5G speeds: up to 1Gbps download, 100Mbps upload. Currently available in select areas of 700+ cities. Check 5G availability for your location in the app. No additional charge for 5G - included in eligible plans."
    },
    {
        "id": "ussd_codes",
        "topic": "ussd",
        "content": "Important USSD codes: *121# - Check balance and validity, *123# - Data balance, *130# - Activate international roaming, *141# - Activate/deactivate services, *198# - Register complaint, *1800# - Customer care. USSD works without internet connection."
    },
    {
        "id": "sim_activation",
        "topic": "account",
        "content": "New SIM activation: (1) Insert SIM in phone, (2) Complete Aadhaar-based eKYC via video call or visit store, (3) Activation within 2 hours of KYC completion, (4) Choose plan during activation or within 24 hours. Port-in from other operator: Submit porting request via SMS 'PORT <number>' to 1900."
    },
    {
        "id": "sim_replacement",
        "topic": "account",
        "content": "SIM replacement (lost/damaged): Visit nearest store with valid ID proof. Replacement fee: Rs 25. New SIM activated within 4 hours. All existing plan benefits continue. For eSIM: Request conversion via app, QR code sent to registered email within 1 hour."
    },
    {
        "id": "account_security",
        "topic": "account",
        "content": "Account security: Enable app lock with biometric/PIN. Never share OTP with anyone. Our executives will never ask for OTP or password. Report suspicious activity immediately via app or 198. SIM swap fraud protection: Mandatory 24-hour cooling period for SIM changes."
    },
    {
        "id": "complaint_process",
        "topic": "support",
        "content": "Complaint process: Level 1 - Customer care (198 or app chat), resolution within 24 hours. Level 2 - Nodal officer (if unresolved after 7 days), email: nodal@telecom.com. Level 3 - Appellate authority (if unresolved after 30 days). Track complaint status via app with ticket number."
    },
    {
        "id": "refund_policy",
        "topic": "billing",
        "content": "Refund policy: Eligible for refund if charged for unsubscribed services, network outage exceeding 24 hours in your area, or billing errors. Refund processed within 7 business days to original payment method or account balance. Partial month refunds calculated on pro-rata basis."
    },
    {
        "id": "value_added",
        "topic": "services",
        "content": "Value-added services: Caller tune (Rs 49/month), call forwarding (free activation, standard call rates apply), call waiting (free), voicemail (Rs 30/month), DND activation (SMS 'START DND' to 1909). Manage all VAS through app or *141# USSD code."
    },
    {
        "id": "wifi_calling",
        "topic": "network",
        "content": "Wi-Fi Calling: Free feature for improved indoor coverage. Works on 500+ phone models. Enable in phone Settings > Connections > Wi-Fi Calling. Calls over Wi-Fi are charged at standard rates (no extra cost). Seamlessly switches between Wi-Fi and cellular during calls."
    },
    {
        "id": "data_rollover",
        "topic": "plans",
        "content": "Data rollover: Available on Premium plan only. Unused daily data (up to 50% of daily quota) rolls over to next day. Maximum rollover accumulation: 10GB. Rollover data expires at end of billing cycle. Rollover data is used after daily quota is exhausted."
    },
]

TEST_QUERIES = [
    # === ANGRY (17 queries) ===
    {
        "query": "This is RIDICULOUS! I've been charged Rs 500 extra on my bill for no reason! Fix this NOW!",
        "emotion": "angry",
        "topic": "billing",
        "intensity": "high",
        "reference_response": "I sincerely apologize for the unexpected charge on your bill. I understand how frustrating this must be. Please check your itemized bill in the app under My Bills section to identify the charge. If it appears incorrect, you can raise a dispute through the app or by calling 198. Disputes are typically resolved within 3-7 business days, and if valid, the refund will be credited within 48 hours."
    },
    {
        "query": "I'm SICK of your terrible network! Calls drop every 5 minutes! This is the worst service ever!",
        "emotion": "angry",
        "topic": "network",
        "intensity": "high",
        "reference_response": "I deeply apologize for the persistent call drops you're experiencing. This is unacceptable and I understand your frustration. Please try enabling VoLTE in your phone settings for better call quality. If you're indoors, moving to an open area may help. I recommend reporting these repeated drops via our app with your location so our network team can investigate and prioritize tower upgrades in your area."
    },
    {
        "query": "WHY was my plan changed without my permission?! I never authorized this! I want answers!",
        "emotion": "angry",
        "topic": "plans",
        "intensity": "high",
        "reference_response": "I'm very sorry about the unauthorized plan change. I completely understand your anger. No plan changes should happen without your consent. Please check your current plan details using *121# or the app. I recommend raising a formal complaint via 198 immediately. If the change was unauthorized, it will be reversed and any extra charges refunded within 48 hours."
    },
    {
        "query": "Your international roaming charges are highway robbery! Rs 3000 for 2 days?! This is a SCAM!",
        "emotion": "angry",
        "topic": "roaming",
        "intensity": "high",
        "reference_response": "I sincerely apologize for the high roaming charges. Without an international roaming pack, charges can add up quickly at Rs 3/MB for data and Rs 25/min for outgoing calls. For future travel, I recommend activating the International Roaming Pack at Rs 599/day which includes 500MB data, 30 min calls, and 25 SMS. You can dispute the current charges by calling 198 or through the app."
    },
    {
        "query": "I've called customer care 5 TIMES about this billing issue and nobody has fixed it! Completely unacceptable!",
        "emotion": "angry",
        "topic": "billing",
        "intensity": "high",
        "reference_response": "I sincerely apologize for the repeated inconvenience. It is completely unacceptable that your billing issue remains unresolved after 5 contacts. I recommend escalating to our Nodal Officer at nodal@telecom.com as your Level 1 resolution has clearly failed. Please include your complaint ticket numbers. If still unresolved after 7 more days, you can escalate to the Appellate Authority."
    },
    {
        "query": "You people are THIEVES! Deducting money from my account for services I never subscribed to!",
        "emotion": "angry",
        "topic": "billing",
        "intensity": "high"
    },
    {
        "query": "My internet has been down for 3 days straight! What am I paying for?! This is outrageous!",
        "emotion": "angry",
        "topic": "network",
        "intensity": "high"
    },
    {
        "query": "I want to speak to a manager RIGHT NOW! Your customer service is absolutely pathetic!",
        "emotion": "angry",
        "topic": "support",
        "intensity": "high"
    },
    {
        "query": "STOP sending me spam messages! I've complained 10 times already! Do you people even care?!",
        "emotion": "angry",
        "topic": "services",
        "intensity": "high"
    },
    {
        "query": "My data is getting consumed even when I'm on WiFi! Your app is stealing my data! FIX THIS!",
        "emotion": "angry",
        "topic": "network",
        "intensity": "high"
    },
    {
        "query": "I was promised 5G coverage in my area and there's NOTHING! False advertising! I want a refund!",
        "emotion": "angry",
        "topic": "network",
        "intensity": "high"
    },
    {
        "query": "How DARE you charge me after I cancelled my subscription! This is fraud!",
        "emotion": "angry",
        "topic": "billing",
        "intensity": "high"
    },
    {
        "query": "Your auto-renewal charged me twice this month! I want my money back immediately!",
        "emotion": "angry",
        "topic": "billing",
        "intensity": "high"
    },
    {
        "query": "I'm filing a complaint with TRAI! You can't keep getting away with these hidden charges!",
        "emotion": "angry",
        "topic": "billing",
        "intensity": "high"
    },
    {
        "query": "Worst telecom company ever! Can't even make a simple phone call without it dropping!",
        "emotion": "angry",
        "topic": "network",
        "intensity": "high"
    },
    {
        "query": "I've been waiting 45 minutes on hold! Nobody picks up! What kind of customer service is this?!",
        "emotion": "angry",
        "topic": "support",
        "intensity": "high"
    },
    {
        "query": "Your company debited money for a plan I explicitly cancelled! Return my money or I'm going to consumer court!",
        "emotion": "angry",
        "topic": "billing",
        "intensity": "high"
    },

    # === FRUSTRATED (17 queries) ===
    {
        "query": "I've tried resetting my network settings three times now and the internet is still painfully slow. I don't know what else to do.",
        "emotion": "frustrated",
        "topic": "network",
        "intensity": "medium",
        "reference_response": "I understand how frustrating this must be, especially after trying multiple times. Since you've already reset network settings, let's try some other steps: First, check if your daily data limit has been exceeded (speed drops to 64kbps after quota). Toggle airplane mode on and off. Also check for any network outage in your area via the app. If the issue persists, please call 198 for tower-level diagnosis in your specific area."
    },
    {
        "query": "Every month there's some new unexpected charge on my bill. I'm really tired of dealing with this.",
        "emotion": "frustrated",
        "topic": "billing",
        "intensity": "medium",
        "reference_response": "I completely understand your frustration with recurring unexpected charges. Let me help you get to the bottom of this. Please check your itemized bill in the app under My Bills to identify the recurring charges. They may be from value-added services. To stop unwanted VAS charges, dial *141# to manage subscriptions. You can also activate DND by sending 'START DND' to 1909 to prevent promotional service activations."
    },
    {
        "query": "I've been trying to activate international roaming for the past 2 hours through the app and it keeps failing.",
        "emotion": "frustrated",
        "topic": "roaming",
        "intensity": "medium",
        "reference_response": "I understand how frustrating this must be, especially with travel plans. Since the app isn't cooperating, try activating international roaming via USSD by dialing *130# from your phone. This works without the app. Please note that roaming should be activated 24 hours before travel. If the USSD method also fails, call 198 for manual activation by our support team."
    },
    {
        "query": "The app says my payment failed but the money was deducted from my bank. This is so frustrating to deal with.",
        "emotion": "frustrated",
        "topic": "billing",
        "intensity": "medium",
        "reference_response": "I understand how frustrating this situation is. When payment is deducted but not reflected, please wait 24 hours for auto-reconciliation between our system and your bank. If it's still not reflected after 24 hours, contact support at 198 with your transaction ID and bank statement showing the deduction. The refund will be processed within 7 business days to your original payment method."
    },
    {
        "query": "I keep getting disconnected from the chatbot before my issue is resolved. This has happened 3 times now.",
        "emotion": "frustrated",
        "topic": "support",
        "intensity": "medium",
        "reference_response": "I'm sorry for the repeated disconnections. That's truly frustrating. For a more reliable support experience, I suggest calling our customer care directly at 198 where you can speak to a representative. Alternatively, you can raise a complaint via the app which creates a ticket you can track. If your issue remains unresolved after 7 days at Level 1, you can escalate to our Nodal Officer."
    },
    {
        "query": "My data speed has been terrible all week. I've already exhausted all the troubleshooting steps on your website.",
        "emotion": "frustrated",
        "topic": "network",
        "intensity": "medium"
    },
    {
        "query": "I signed up for auto-pay but it didn't work and now I have a late fee. This shouldn't be happening.",
        "emotion": "frustrated",
        "topic": "billing",
        "intensity": "medium"
    },
    {
        "query": "My SIM replacement has been pending for 5 days now. The store keeps saying 'tomorrow'. Getting really tired of this.",
        "emotion": "frustrated",
        "topic": "account",
        "intensity": "medium"
    },
    {
        "query": "The 5G symbol shows on my phone but the speed is worse than 4G. What's the point?",
        "emotion": "frustrated",
        "topic": "network",
        "intensity": "medium"
    },
    {
        "query": "I've raised 3 complaints about call drops in my area and nothing has changed in 2 months.",
        "emotion": "frustrated",
        "topic": "network",
        "intensity": "medium"
    },
    {
        "query": "Your USSD codes never work properly on my phone. *121# just shows an error every time.",
        "emotion": "frustrated",
        "topic": "ussd",
        "intensity": "medium"
    },
    {
        "query": "I tried to upgrade my plan online and it charged me for both the old and new plan. Now I have to sort this out again.",
        "emotion": "frustrated",
        "topic": "plans",
        "intensity": "medium"
    },
    {
        "query": "Wi-Fi calling keeps turning off on its own. I've enabled it like 20 times this week.",
        "emotion": "frustrated",
        "topic": "network",
        "intensity": "medium"
    },
    {
        "query": "My number was ported out without my consent and nobody at customer care seems to know how to fix it.",
        "emotion": "frustrated",
        "topic": "account",
        "intensity": "high"
    },
    {
        "query": "The app crashes every time I try to view my bill details. It's been like this for weeks.",
        "emotion": "frustrated",
        "topic": "billing",
        "intensity": "medium"
    },
    {
        "query": "I've been promised a callback three times and nobody ever calls. Why even offer that option?",
        "emotion": "frustrated",
        "topic": "support",
        "intensity": "medium"
    },
    {
        "query": "Every time I travel to a rural area, I completely lose signal. It's been years and no improvement.",
        "emotion": "frustrated",
        "topic": "network",
        "intensity": "medium"
    },

    # === HAPPY (16 queries) ===
    {
        "query": "Thank you so much! The billing issue was resolved perfectly. Great customer service!",
        "emotion": "happy",
        "topic": "billing",
        "intensity": "high",
        "reference_response": "Thank you so much for your kind words! We're thrilled that your billing issue was resolved to your satisfaction. Your feedback means a lot to our team. If any billing questions come up in the future, you can always check your itemized bill in the app or reach out to us at 198. We're here to help anytime!"
    },
    {
        "query": "I just upgraded to the Premium plan and the 5G speed is amazing! Really happy with the service!",
        "emotion": "happy",
        "topic": "plans",
        "intensity": "high",
        "reference_response": "That's wonderful to hear! The Premium plan with 5G is a fantastic choice. You're getting speeds up to 1Gbps download and 100Mbps upload. Don't forget you also have Netflix Basic, Amazon Prime Video Mobile, and Disney+ Hotstar included, plus data rollover where unused daily data carries over to the next day. Enjoy the upgraded experience!"
    },
    {
        "query": "Your support team was incredibly helpful yesterday. Resolved my roaming issue in minutes!",
        "emotion": "happy",
        "topic": "roaming",
        "intensity": "medium",
        "reference_response": "Thank you for the wonderful feedback! We're glad our team could resolve your roaming issue quickly. For future trips, remember you can activate international roaming via *130# or through the app, and the International Roaming Pack at Rs 599/day covers 50+ countries. Safe travels!"
    },
    {
        "query": "The family plan is a great deal! All four of us are saving money compared to individual plans. Thanks!",
        "emotion": "happy",
        "topic": "plans",
        "intensity": "medium",
        "reference_response": "So glad you're enjoying the Family Plan! It's designed to give great value for families. Each member gets 2GB daily data and unlimited calls, plus you share a 50GB bonus data pool. The primary number also gets Netflix Basic included. If you ever need to adjust connections, just visit the app or call 198."
    },
    {
        "query": "Just wanted to say the network quality has improved significantly in my area. Really appreciate it!",
        "emotion": "happy",
        "topic": "network",
        "intensity": "medium",
        "reference_response": "Thank you for noticing and sharing your feedback! We've been investing in network upgrades and it's great to hear you're experiencing the improvement. We currently have 4G in 99% of urban areas and 5G in 700+ cities. If you're on a Premium plan, you can enjoy 5G speeds at no additional cost. Keep the feedback coming!"
    },
    {
        "query": "The refund was processed so quickly! Didn't expect such fast resolution. Kudos to your team!",
        "emotion": "happy",
        "topic": "billing",
        "intensity": "high"
    },
    {
        "query": "I love the Wi-Fi calling feature! Perfect for my basement office where cell signal is weak. Thanks for this!",
        "emotion": "happy",
        "topic": "network",
        "intensity": "medium"
    },
    {
        "query": "Your app is really user-friendly! I was able to change my plan and check my bill easily. Nice work!",
        "emotion": "happy",
        "topic": "plans",
        "intensity": "medium"
    },
    {
        "query": "International roaming worked flawlessly during my trip to Singapore! Didn't have a single issue!",
        "emotion": "happy",
        "topic": "roaming",
        "intensity": "high"
    },
    {
        "query": "The data rollover feature on Premium plan is fantastic! No more wasted data. Best decision to upgrade!",
        "emotion": "happy",
        "topic": "plans",
        "intensity": "medium"
    },
    {
        "query": "I'm really satisfied with my plan. Good value for money and the network is reliable. Keep it up!",
        "emotion": "happy",
        "topic": "plans",
        "intensity": "medium"
    },
    {
        "query": "Thanks for the quick SIM replacement! Was up and running in 2 hours. Excellent service!",
        "emotion": "happy",
        "topic": "account",
        "intensity": "medium"
    },
    {
        "query": "The eSIM setup was so smooth! Just scanned the QR code and it was done. Very impressed!",
        "emotion": "happy",
        "topic": "account",
        "intensity": "medium"
    },
    {
        "query": "Your 5G coverage in Bangalore is excellent! Getting 800Mbps consistently. Very happy customer here!",
        "emotion": "happy",
        "topic": "network",
        "intensity": "high"
    },
    {
        "query": "Just wanted to appreciate the caller tune feature. Easy to set up and my friends love it!",
        "emotion": "happy",
        "topic": "services",
        "intensity": "low"
    },
    {
        "query": "The data add-on packs are so convenient. Bought 6GB for a trip and it was seamless. Thanks!",
        "emotion": "happy",
        "topic": "plans",
        "intensity": "medium"
    },

    # === NEUTRAL (17 queries) ===
    {
        "query": "What are the available prepaid plans under Rs 500?",
        "emotion": "neutral",
        "topic": "plans",
        "intensity": "low",
        "reference_response": "We have two prepaid plans under Rs 500. The Basic Plan at Rs 199/month includes 1.5GB daily data, unlimited local/STD calls, and 100 SMS/day. The Standard Plan at Rs 399/month includes 2GB daily data, unlimited calls including roaming incoming, 100 SMS/day, and free JioTV and JioCinema access. Both have 28-day validity."
    },
    {
        "query": "How do I check my remaining data balance?",
        "emotion": "neutral",
        "topic": "ussd",
        "intensity": "low",
        "reference_response": "You can check your remaining data balance by dialing *123# from your phone. This USSD code works without an internet connection. Alternatively, you can check your balance through the app under your account section, or dial *121# for a complete balance overview including data, calls, and SMS remaining."
    },
    {
        "query": "What is the process for activating international roaming?",
        "emotion": "neutral",
        "topic": "roaming",
        "intensity": "low",
        "reference_response": "To activate international roaming, dial *130# from your phone or activate through the app. Please do this at least 24 hours before travel. The International Roaming Pack costs Rs 599/day and includes 500MB data, 30 minutes of calls, and 25 SMS, available in 50+ countries. Without the pack, rates are Rs 3/MB for data, Rs 15/min incoming, and Rs 25/min outgoing."
    },
    {
        "query": "Can you tell me about the family plan details?",
        "emotion": "neutral",
        "topic": "plans",
        "intensity": "low",
        "reference_response": "The Family Plan costs Rs 1199/month for up to 4 connections. Each member gets 2GB daily data and unlimited calls. There's also a shared 50GB bonus data pool for the family. The primary number gets Netflix Basic included. The plan has a 28-day validity period. You can manage connections through the app."
    },
    {
        "query": "What payment methods are accepted for bill payment?",
        "emotion": "neutral",
        "topic": "billing",
        "intensity": "low",
        "reference_response": "We accept several payment methods: UPI (instant processing), credit/debit cards (instant), net banking (up to 2 hours), and auto-pay via bank mandate. If a payment fails, you can retry after 30 minutes. You can also set up auto-pay for hassle-free monthly payments. All payments can be made through the app."
    },
    {
        "query": "How do I enable Wi-Fi calling on my phone?",
        "emotion": "neutral",
        "topic": "network",
        "intensity": "low"
    },
    {
        "query": "What is the validity period of the Standard plan?",
        "emotion": "neutral",
        "topic": "plans",
        "intensity": "low"
    },
    {
        "query": "I need the USSD code for checking my account balance.",
        "emotion": "neutral",
        "topic": "ussd",
        "intensity": "low"
    },
    {
        "query": "Is 5G available in Chennai?",
        "emotion": "neutral",
        "topic": "network",
        "intensity": "low"
    },
    {
        "query": "How do I port my number from another operator?",
        "emotion": "neutral",
        "topic": "account",
        "intensity": "low"
    },
    {
        "query": "What happens if I exceed my daily data limit?",
        "emotion": "neutral",
        "topic": "plans",
        "intensity": "low"
    },
    {
        "query": "Can I convert my physical SIM to eSIM?",
        "emotion": "neutral",
        "topic": "account",
        "intensity": "low"
    },
    {
        "query": "What are the charges for international roaming in the USA?",
        "emotion": "neutral",
        "topic": "roaming",
        "intensity": "low"
    },
    {
        "query": "How do I set up auto-pay for my monthly bill?",
        "emotion": "neutral",
        "topic": "billing",
        "intensity": "low"
    },
    {
        "query": "What is the difference between the Standard and Premium plan?",
        "emotion": "neutral",
        "topic": "plans",
        "intensity": "low"
    },
    {
        "query": "How long does SIM replacement take?",
        "emotion": "neutral",
        "topic": "account",
        "intensity": "low"
    },
    {
        "query": "Where can I find the nearest store for KYC verification?",
        "emotion": "neutral",
        "topic": "account",
        "intensity": "low"
    },

    # === CONFUSED (17 queries) ===
    {
        "query": "I'm not sure what plan I'm currently on. How do I check? I think I was on the Basic plan but my bill shows Rs 399?",
        "emotion": "confused",
        "topic": "plans",
        "intensity": "medium",
        "reference_response": "I can help you figure this out. To check your current plan, dial *121# or open the app and go to My Account. If your bill shows Rs 399, you're likely on the Standard Plan, not the Basic Plan (which is Rs 199). The Standard Plan includes 2GB daily data and unlimited calls. It's possible your plan was upgraded at some point. If you didn't authorize a change, please contact 198 to investigate."
    },
    {
        "query": "My bill has some charge called 'VAS' on it. I have no idea what that is. Can someone explain?",
        "emotion": "confused",
        "topic": "billing",
        "intensity": "medium",
        "reference_response": "VAS stands for Value-Added Services. These are additional services like caller tune (Rs 49/month), voicemail (Rs 30/month), or other premium subscriptions that may have been activated on your number. You can check and manage your active VAS subscriptions by dialing *141#. If you didn't subscribe to any, you can deactivate them through the same code and dispute the charges by calling 198."
    },
    {
        "query": "I don't understand the difference between data rollover and data add-on. Are they the same thing?",
        "emotion": "confused",
        "topic": "plans",
        "intensity": "medium",
        "reference_response": "They're different features. Data rollover is available only on the Premium Plan. It automatically carries over up to 50% of your unused daily data to the next day, with a maximum accumulation of 10GB. It resets at the end of your billing cycle. Data add-ons are separate packs you purchase when you need extra data, like 1GB for Rs 19 or 6GB for Rs 98. Add-on data is used before your daily quota."
    },
    {
        "query": "My phone shows 'E' instead of 4G sometimes. What does that mean? Is something wrong?",
        "emotion": "confused",
        "topic": "network",
        "intensity": "medium",
        "reference_response": "The 'E' stands for EDGE, which is a slower 2G data connection. This happens when your phone can't connect to a 4G or 3G tower, usually in areas with weaker coverage. It's not a phone problem. To fix it, make sure 4G/5G is enabled in your phone's network settings. If you frequently see 'E' in a specific area, it may have limited coverage. You can check our coverage map in the app."
    },
    {
        "query": "I got a message saying my plan was renewed but also a message saying payment failed. Which one is it?",
        "emotion": "confused",
        "topic": "billing",
        "intensity": "medium",
        "reference_response": "I understand the confusion with contradictory messages. This can happen when auto-renewal tries to charge your payment method. If the payment actually failed, your plan may enter a grace period of 3 days during which services continue. Check your bank statement to confirm whether the amount was deducted. Also check the app under My Bills for the current status. If payment did fail, please make a manual payment within the grace period to avoid the Rs 25 late fee."
    },
    {
        "query": "What's the difference between VoLTE and Wi-Fi calling? Do I need both? I'm confused about which to enable.",
        "emotion": "confused",
        "topic": "network",
        "intensity": "medium"
    },
    {
        "query": "I ported my number but I'm still getting messages from my old operator. Is the porting complete or not?",
        "emotion": "confused",
        "topic": "account",
        "intensity": "medium"
    },
    {
        "query": "The app shows I have 0 data left but I've barely used my phone today. I don't understand how that's possible.",
        "emotion": "confused",
        "topic": "plans",
        "intensity": "medium"
    },
    {
        "query": "I activated international roaming but I'm not sure if it's working. How do I verify before my flight?",
        "emotion": "confused",
        "topic": "roaming",
        "intensity": "medium"
    },
    {
        "query": "Someone told me I need a special SIM for 5G. Is that true or does my current SIM work?",
        "emotion": "confused",
        "topic": "network",
        "intensity": "low"
    },
    {
        "query": "I see two different amounts on my bill - one says Rs 399 and another says Rs 448. What's the correct amount?",
        "emotion": "confused",
        "topic": "billing",
        "intensity": "medium"
    },
    {
        "query": "The USSD code *121# shows different information than what the app shows. Which one should I trust?",
        "emotion": "confused",
        "topic": "ussd",
        "intensity": "medium"
    },
    {
        "query": "I thought unlimited calls means free calls to any number. But I was charged for some calls. What's 'unlimited' then?",
        "emotion": "confused",
        "topic": "plans",
        "intensity": "medium"
    },
    {
        "query": "My account says 'active' but I can't make calls. This doesn't make sense.",
        "emotion": "confused",
        "topic": "account",
        "intensity": "medium"
    },
    {
        "query": "I received a refund of Rs 150 but I claimed Rs 250. Why is the amount different?",
        "emotion": "confused",
        "topic": "billing",
        "intensity": "medium"
    },
    {
        "query": "What exactly does 'fair usage policy' mean? Does it limit my unlimited plan?",
        "emotion": "confused",
        "topic": "plans",
        "intensity": "medium"
    },
    {
        "query": "I'm getting different plan prices on the app vs the website. Which one is correct?",
        "emotion": "confused",
        "topic": "plans",
        "intensity": "medium"
    },

    # === WORRIED (16 queries) ===
    {
        "query": "I think someone might have accessed my account. I got an OTP I didn't request. What should I do?",
        "emotion": "worried",
        "topic": "account",
        "intensity": "high",
        "reference_response": "I understand your concern about account security. Please don't share the received OTP with anyone. Our executives will never ask for your OTP or password. I recommend immediately enabling app lock with biometric/PIN for extra security. Report this suspicious activity via the app or by calling 198. Rest assured, we have a mandatory 24-hour cooling period for any SIM changes, so your account has built-in protection against SIM swap fraud."
    },
    {
        "query": "My phone was stolen and I'm worried someone might misuse my SIM. How do I block it immediately?",
        "emotion": "worried",
        "topic": "account",
        "intensity": "high",
        "reference_response": "I'm sorry about your stolen phone. Please don't worry, we'll help secure your account immediately. Call 198 right away from another phone to request an immediate SIM block. You can also visit the nearest store with a valid ID to get the SIM blocked and request a replacement. The replacement SIM costs Rs 25 and will be activated within 4 hours. All your existing plan benefits will continue on the new SIM."
    },
    {
        "query": "I accidentally shared my OTP with someone who called claiming to be from your company. Am I at risk?",
        "emotion": "worried",
        "topic": "account",
        "intensity": "high",
        "reference_response": "I understand your worry. Our executives will never ask for your OTP or password over a call. Since you shared the OTP, please take immediate steps: Call 198 to report this and request enhanced security on your account. Enable app lock with biometric/PIN. Monitor your account for any unauthorized changes. We have a mandatory 24-hour cooling period for SIM changes, which provides protection. Please also check your linked bank accounts for any suspicious activity."
    },
    {
        "query": "My bill amount suddenly jumped from Rs 399 to Rs 800 this month. I'm concerned there might be unauthorized charges.",
        "emotion": "worried",
        "topic": "billing",
        "intensity": "medium",
        "reference_response": "I understand your concern about the bill increase. Please check your itemized bill in the app under My Bills section to see exactly what charges make up the Rs 800 total. Common causes include value-added services, data add-on purchases, or international calls. If you find charges you didn't authorize, raise a dispute through the app or call 198. Disputes are resolved within 3-7 business days, and valid refunds are credited within 48 hours."
    },
    {
        "query": "I'm travelling abroad tomorrow and I'm not sure if my roaming pack will work. What if I get charged without the pack?",
        "emotion": "worried",
        "topic": "roaming",
        "intensity": "medium",
        "reference_response": "I understand your concern before the trip. To verify your roaming pack is active, dial *130# or check the app under My Services. The International Roaming Pack at Rs 599/day covers 50+ countries including popular destinations. If it's not active yet, activate it now via *130# since it needs 24 hours. Without the pack, charges are Rs 3/MB for data, Rs 15/min incoming, and Rs 25/min outgoing. If you'd like to be safe, you can keep data roaming off on your phone and use Wi-Fi instead."
    },
    {
        "query": "I got a message saying my number will be deactivated in 7 days. I don't want to lose my number. What do I do?",
        "emotion": "worried",
        "topic": "account",
        "intensity": "high"
    },
    {
        "query": "My auto-pay failed and I don't want to lose my plan benefits. Will there be any service disruption?",
        "emotion": "worried",
        "topic": "billing",
        "intensity": "medium"
    },
    {
        "query": "I'm seeing some unknown deductions from my account. Is my account compromised?",
        "emotion": "worried",
        "topic": "billing",
        "intensity": "high"
    },
    {
        "query": "My child might have accidentally subscribed to some premium services on my number. How do I check and stop it?",
        "emotion": "worried",
        "topic": "services",
        "intensity": "medium"
    },
    {
        "query": "I sent my Aadhaar for KYC last week. Is my personal information safe with your company?",
        "emotion": "worried",
        "topic": "account",
        "intensity": "medium"
    },
    {
        "query": "My data is being consumed very fast even though I'm not using much. Could there be a virus using my data?",
        "emotion": "worried",
        "topic": "network",
        "intensity": "medium"
    },
    {
        "query": "I got a missed call from an international number and now I'm worried about call-back scams. Did it affect my account?",
        "emotion": "worried",
        "topic": "account",
        "intensity": "medium"
    },
    {
        "query": "I'm going to a remote area for a trek. Will I have any network coverage? I'm concerned about emergencies.",
        "emotion": "worried",
        "topic": "network",
        "intensity": "medium"
    },
    {
        "query": "My number is linked to my bank accounts. If the SIM gets cloned, could someone access my banking?",
        "emotion": "worried",
        "topic": "account",
        "intensity": "high"
    },
    {
        "query": "The payment portal timed out but money was debited. Will I get my money back?",
        "emotion": "worried",
        "topic": "billing",
        "intensity": "medium"
    },
    {
        "query": "I haven't recharged in 20 days and my validity ends in 8 days. Will I lose my number if I don't recharge in time?",
        "emotion": "worried",
        "topic": "account",
        "intensity": "medium"
    },
]

# Summary statistics
EMOTION_DISTRIBUTION = {
    "angry": 17,
    "frustrated": 17,
    "happy": 16,
    "neutral": 17,
    "confused": 17,
    "worried": 16,
}

TOPIC_DISTRIBUTION = {}
for q in TEST_QUERIES:
    TOPIC_DISTRIBUTION[q["topic"]] = TOPIC_DISTRIBUTION.get(q["topic"], 0) + 1


def get_queries():
    """Return all test queries."""
    return TEST_QUERIES


def get_knowledge_base():
    """Return the telecom knowledge base documents."""
    return TELECOM_KNOWLEDGE_BASE


def get_emotion_labels():
    """Return just (query, emotion) pairs for evaluation."""
    return [(q["query"], q["emotion"]) for q in TEST_QUERIES]


if __name__ == "__main__":
    print(f"Total queries: {len(TEST_QUERIES)}")
    print(f"Emotion distribution: {EMOTION_DISTRIBUTION}")
    print(f"Topic distribution: {TOPIC_DISTRIBUTION}")
    print(f"Knowledge base entries: {len(TELECOM_KNOWLEDGE_BASE)}")
