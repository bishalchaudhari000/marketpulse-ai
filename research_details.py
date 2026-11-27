"""MarketPulse AI research overview. Displays historical findings only."""
import streamlit as st


@st.dialog('Research & Findings', width='large')
def show_research_details():
    st.caption('MarketPulse AI | Machine Learning Research | Historical results')
    a,b,c = st.columns(3)
    a.metric('Experiments',10)
    b.metric('Stocks studied',6)
    c.metric('Research objectives',3)
    st.subheader('Research Objective')
    st.write('Can machine learning predict tomorrow\'s stock price, tell us whether it will go up or down, or help us anticipate how much it might fluctuate? We investigated these three questions in sequence. When a model failed to beat a simple benchmark, we changed the question or the model rather than treating an attractive prediction chart as evidence of success.')
    st.caption('Price and direction studies: AAPL, MSFT, NVDA, TSLA, AMZN and GOOGL. Volatility experiments: AAPL only.')
    with st.expander('How we evaluated success'):
        st.markdown("""
**Did the model actually help?** We compared each model with a simple prediction that did not require machine learning. For a price forecast, that meant using the latest closing price. For classification, one basic approach was to predict whichever outcome occurred most often in the training data.

**How close were the predictions?** For stock prices, we measured the average error in dollars (MAE). A smaller error meant a better forecast. For direction and volatility, we checked how often the models were correct and used balanced accuracy to give both possible outcomes equal importance. A balanced accuracy near 50% offers little evidence of useful classification.

**Was the test fair?** We trained the models on older market data and tested them on later data, without letting future outcomes enter the training process. For multi-day forecasts, we also checked separate, non-overlapping forecast periods where applicable. We wanted to see whether any improvement was dependable, not just a good-looking number.
""")
    st.divider()

    with st.expander('Experiments 1-6: Random Forest Optimization'):
        st.subheader('Can we predict the next stock price?')
        st.write('Our starting point was a Random Forest that predicted the next closing price. It struggled when prices moved beyond the range it had learned from, so we investigated whether a different approach could improve its forecasts.')
        st.markdown("""
**Experiments 1-4:** We evaluated the original model, switched to predicting price changes as percentage returns, used recent returns as inputs, and tuned the forest to be less complex.

**Experiment 5:** We tested the improved model across six stocks to see whether the improvement extended beyond Apple.

**Experiment 6:** We compared simple return-based inputs with additional technical indicators. Adding more information did not improve the AAPL result over lagged returns alone.
""")
        st.markdown('**Key finding:** The optimized model reduced AAPL price error by 84.61% and improved on the original Random Forest for all six stocks. However, it beat the simple latest-price forecast on only one stock, NVDA. Improving an existing model was not enough to prove that it could reliably forecast the market.')
        st.caption('Detailed model explanations and price comparisons are available in the Random Forest model windows.')

    with st.expander('Experiment 7: Stock Direction and Prediction Horizons'):
        st.subheader('Can we at least predict up or down?')
        st.write('Since forecasting exact prices proved difficult, we asked a simpler question: could a model tell us whether the price would rise or fall? We also wanted to know whether looking further ahead would help.')
        st.write('We compared Logistic Regression, Random Forest and Support Vector Machine across six stocks, using roughly ten years of historical data and four prediction horizons: 1, 5, 10 and 20 trading days.')
        st.markdown('**Key finding:** Longer horizons generally produced higher raw accuracy, but the simple majority-class prediction improved as well. All three models remained near 50% balanced accuracy. We found no consistent directional advantage, so we shifted our attention from the direction of price changes to their size.')
        st.caption('This historical horizon study is separate from the custom next-day classifiers in the sidebar.')

    with st.expander('Experiments 8-10: Volatility and Adaptive Learning'):
        st.subheader('Can we anticipate how much prices may fluctuate?')
        st.write('Even if we cannot predict whether a stock will rise or fall, we might still be able to identify whether the next few days will be relatively calm or volatile. We tested this idea using AAPL and a five-trading-day forecast.')
        st.markdown("""
**Experiment 8:** We compared Logistic Regression, Random Forest and SVM against simple volatility predictions. Logistic Regression showed the most promising result, with 57.15% balanced accuracy versus 55.21% for the strongest simple baseline.

**Experiment 9:** We tested whether updating the model with newer data would help. Monthly retraining using an expanding history reached 57.81% balanced accuracy, but its small improvement over the fixed model did not hold in the non-overlapping test. Shorter rolling training windows also performed worse on the full test set.

**Experiment 10:** We added broader market information, including market and sector ETFs, the VIX and Treasury yields. None of the tested combinations improved balanced accuracy over using AAPL data alone.
""")
        st.markdown('**Key finding:** Volatility showed a modest predictive advantage on AAPL, making it our most promising direction for further study. The results do not establish reliable predictions for other stocks, future periods or profitable trades.')
        st.caption('The volatility prediction panel contains the model details and current forecast explanations.')

    st.divider()
    with st.expander('Overall Research Conclusion', expanded=True):
        st.subheader('What did our investigation demonstrate?')
        st.write('The objective was not simply to produce predictions, but to determine whether those predictions contained useful information beyond a simple alternative. The experiments show why this distinction matters. A more sophisticated model may produce a convincing chart or a better score than an earlier version while providing little or no additional forecasting value.')
        st.write('For exact prices, predicting returns and reducing Random Forest complexity substantially improved the original approach. Nevertheless, the optimized model beat persistence on only one of six stocks. For price direction, extending the horizon increased raw accuracy, but the majority baseline improved too; balanced accuracy stayed near 50%. Neither result demonstrated a dependable way to anticipate the direction of the market.')
        st.subheader('Why was stock direction so difficult to predict?')
        st.write('We tested several machine learning approaches, including Logistic Regression, Random Forest, Support Vector Machine, Decision Trees and XGBoost, and explored different features, model settings and prediction horizons. Despite these efforts, balanced accuracy in our directional studies generally remained around 50%. This suggests that the historical inputs we used contained limited reliable information about whether prices would rise or fall in the periods we tested.')
        st.write('One possible explanation is that stock prices are influenced by much more than their previous movements. Wars, geopolitical tensions, political announcements, unexpected interest-rate decisions, earnings surprises and breaking news can change investor expectations and move prices very quickly. Our models mainly learned from historical price, volume and related market indicators. They did not directly observe or anticipate these unexpected events before they occurred.')
        st.write('We also tested broader market indicators in our volatility research, but they did not improve balanced accuracy. This does not prove that missing real-world information caused the weak directional results, or that adding news and economic data would solve the problem. Some events are inherently difficult to predict, and even when news becomes available, markets may react before a model can use it. Future work could examine time-stamped news, economic announcements and sentiment data, using only information available at the time of each prediction.')
        st.write('Volatility was the most promising research direction in our tests. Fixed Logistic Regression modestly exceeded the simple historical-volatility baseline on AAPL, and expanding-window learning gave the highest full-holdout balanced accuracy of the tested adaptive strategies. The improvement from retraining was small and did not survive the non-overlapping comparison. Adding more external information also failed to improve balanced accuracy. These findings favor a cautious interpretation rather than a claim of a market-predicting breakthrough.')
        st.subheader('Research limitations')
        st.markdown('- Market behavior changes over time; historical patterns may not continue.\n- Six stocks are not representative of every market, and the volatility study was restricted to AAPL.\n- Related experiments reused historical holdouts, so repeated model choices may be influenced by test results. The reported scores are retrospective, not independent prospective validation.\n- Adjacent multi-day forecast windows overlap. Non-overlapping subsamples help assess this issue but are smaller and noisier.\n- Price MAE, directional accuracy and volatility balanced accuracy measure different tasks on different samples; they are not directly comparable performance scores.\n- We did not establish statistical significance, profitability after trading costs, or reliable performance on unseen future periods.')
        st.subheader('Final assessment')
        st.write('MarketPulse AI should be understood as an experimental financial analytics platform rather than a system that can reliably forecast the market or recommend profitable trades. Its value is in showing how different machine-learning approaches behave, how to compare them against appropriate baselines, and how to recognize the limits of apparent predictive performance. The research gives users a reason to question a forecast rather than accept it simply because it came from an algorithm.')
        st.write('Within the scope of our experiments, forecasting relative volatility deserves more attention than attempting to predict an exact price or a consistent up/down movement. This is a direction for future independent validation, not a claim that volatility is universally easier to predict. We integrated the optimized Random Forest and fixed/expanding volatility classifiers to demonstrate the approaches that emerged from the investigation, while retaining the original models for comparison. The resulting application makes the research process visible: hypothesis, evaluation, comparison, revision and a qualified conclusion.')
        st.write('The central lesson is that successful machine learning is not measured by model complexity or the number of algorithms implemented. It is measured by whether a model consistently improves on an appropriate baseline under a fair evaluation. Finding where an approach fails is a meaningful engineering result, because it prevents unsupported conclusions and helps identify better questions to investigate.')
    st.caption('Historical experimental results only. No model training, market downloads or trading actions occur in this research window.')
