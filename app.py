import streamlit as st
import pickle
import numpy as np

# Load all precomputed model artifacts from the notebook pipeline
@st.cache_resource
def load_artifacts():
    with open('artifacts.pkl', 'rb') as f:
        return pickle.load(f)

artifacts = load_artifacts()
km_model   = artifacts['km_model']
scaler     = artifacts['scaler']
segment_map = artifacts['segment_map']
item_sim_df = artifacts['item_sim_df']
product_list = artifacts['product_list']

# Page configuration
st.set_page_config(page_title='Shopper Spectrum', layout='wide', page_icon='')

# Sidebar navigation
st.sidebar.title('Shopper Spectrum')
page = st.sidebar.radio('Navigate', ['Home', 'Customer Segmentation', 'Product Recommendation'])

if page == 'Home':
    st.title('Shopper Spectrum')
    st.subheader('Customer Segmentation and Product Recommendations in E-Commerce')

    st.markdown("""
    This app provides two analytical tools built on an online retail transaction dataset:

    **Customer Segmentation**
    Enter a customer's Recency, Frequency, and Monetary (RFM) values to predict
    which segment they belong to. The model uses KMeans clustering trained on ~4,300 customers.

    **Product Recommendation**
    Enter a product name to get 5 similar products based on item-based collaborative
    filtering using cosine similarity on purchase history.
    """)

    st.markdown('---')
    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Customers Segmented', '4,338')
    col2.metric('Products Indexed', f'{len(product_list):,}')
    col3.metric('Clustering Algorithm', 'KMeans (k=4)')
    col4.metric('Similarity Metric', 'Cosine')

    st.markdown('---')
    st.subheader('Customer Segments')
    seg_data = {
        'Segment': ['High-Value', 'Regular', 'Occasional', 'At-Risk'],
        'Description': [
            'Recent, frequent, high spend — top VIP customers',
            'Recent, moderate frequency and spend — steady loyal base',
            'Low frequency, moderate recency — infrequent buyers',
            'High recency (not purchased in a long time), very low activity'
        ],
        'Recommended Action': [
            'Reward with loyalty programs',
            'Upsell and cross-sell',
            'Send personalized offers to re-engage',
            'Launch win-back campaigns immediately'
        ]
    }
    st.table(seg_data)


elif page == 'Customer Segmentation':
    st.title('Customer Segmentation')
    st.write('Enter the customer RFM values below to predict their segment.')

    col1, col2, col3 = st.columns(3)
    recency   = col1.number_input('Recency (days since last purchase)', min_value=0, max_value=1000, value=30)
    frequency = col2.number_input('Frequency (number of purchases)', min_value=1, max_value=500, value=5)
    monetary  = col3.number_input('Monetary (total spend)', min_value=0.0, value=500.0, step=10.0)

    if st.button('Predict Segment'):
        # Scale the input using the same scaler fitted on the training RFM data
        rfm_input = np.array([[recency, frequency, monetary]])
        rfm_scaled = scaler.transform(rfm_input)
        cluster_id = km_model.predict(rfm_scaled)[0]
        segment = segment_map.get(cluster_id, 'Unknown')

        # Color code the result to give quick visual feedback
        color_map = {
            'High-Value': 'green',
            'Regular': 'blue',
            'Occasional': 'orange',
            'At-Risk': 'red'
        }
        color = color_map.get(segment, 'gray')

        st.markdown(f'### Predicted Segment: :{color}[{segment}]')

        description_map = {
            'High-Value': 'This customer is a top-tier buyer with recent, frequent, and high-value purchases. Prioritize with exclusive rewards.',
            'Regular': 'This customer purchases moderately and consistently. Good candidate for upsell and loyalty nudges.',
            'Occasional': 'This customer buys infrequently. Consider sending personalized promotions to increase purchase rate.',
            'At-Risk': 'This customer has not purchased recently and has low activity. Launch a win-back campaign immediately.'
        }
        st.info(description_map.get(segment, ''))

        # Show the cluster id for transparency
        st.caption(f'Internal cluster id: {cluster_id}')


elif page == 'Product Recommendation':
    st.title('Product Recommender')
    st.write('Enter a product name to get 5 similar product recommendations.')

    # Autocomplete from the known product list for usability
    product_input = st.selectbox(
        'Select or type a product name',
        options=[''] + sorted(product_list),
        index=0
    )

    if st.button('Get Recommendations'):
        if not product_input:
            st.warning('Please select or enter a product name.')
        elif product_input not in item_sim_df.index:
            st.error(f'Product "{product_input}" not found in the catalog.')
        else:
            similar = (
                item_sim_df[product_input]
                .drop(product_input)
                .sort_values(ascending=False)
                .head(5)
            )

            st.markdown(f'**Top 5 recommendations for:** {product_input}')
            st.markdown('---')

            for rank, (prod, score) in enumerate(similar.items(), 1):
                col_rank, col_name, col_score = st.columns([1, 7, 2])
                col_rank.markdown(f'**#{rank}**')
                col_name.write(prod)
                col_score.write(f'Similarity: {score:.3f}')

            st.caption('Similarity computed using cosine similarity on the customer-product purchase matrix.')
