import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import statsmodels.api as sm

# --- 页面基础设置 ---
st.set_page_config(
    page_title="市场温度计与趋势策略回测平台",
    page_icon="🌡️",
    layout="wide"
)

# --- 注入自定义CSS以调整字体大小和美化表格 ---
st.markdown("""
    <style>
    /* 调整页面标题和副标题字体，加大到更醒目的尺寸 */
    h1 {font-size: 3.5rem !important;}
    h2 {font-size: 2.5rem !important;}
    h3 {font-size: 2rem !important;}
    /* 调整普通文本、info框和表格字体 */
    .stMarkdown p, .stMarkdown ol, .stMarkdown ul, .st-bz, .st-bi {
        font-size: 1.2rem !important; /* 进一步增大为更易读的尺寸 */
    }
    /* 调整Expander的标题字体 */
    .streamlit-expanderHeader {
        font-size: 1.5rem !important;
        font-weight: bold; /* 加粗 Expander 标题 */
    }
    /* 调整所有组件的标签字体 (例如 slider, selectbox, checkbox等) */
    .stSelectbox > label, .stSlider > label, .stRadio > label, .stNumberInput > label, .stCheckbox > label {
        font-size: 1.4rem !important;
        font-weight: bold !important;
    }
    /* 调整st.metric组件的字体 */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem !important; /* 增大度量值 */
    }
    [data-testid="stMetricLabel"] {
        font-size: 1.4rem !important; /* 增大标签值 */
    }
    /* 调整表格字体，使其更大更清晰 */
    .dataframe {
        font-size: 1.2rem !important; /* 进一步增大表格整体字体 */
    }
    /* 调整表格中的单元格字体 */
    .ag-theme-streamlit .ag-header-cell-text, .ag-theme-streamlit .ag-cell-value {
        font-size: 1.4rem !important; /* 进一步增大表格单元格字体 */
    }
    /* 减少不必要的内边距，让布局更紧凑 */
    .st-bu {
        padding-top: 0rem;
        padding-bottom: 0rem;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 数据模块 (修改后) ---
@st.cache_data(ttl=3600)
def load_excel_data(uploaded_file, index_name):
    """从上传的Excel文件加载数据并处理"""
    if uploaded_file is None:
        st.error("请先上传数据文件。")
        return None
    try:
        df = pd.read_excel(uploaded_file)
        st.success(f"成功加载文件: {uploaded_file.name}")
        
        # 动态构建列名
        price_col_name = f'指数点位'
        thermometer_col_name = f'{index_name}指数温度计'
        
        if price_col_name not in df.columns or thermometer_col_name not in df.columns:
            st.error(f"上传文件中缺少所需的列。请确保文件包含 '{price_col_name}' 和 '{thermometer_col_name}'。")
            return None

        df['交易日期'] = pd.to_datetime(df['交易日期'])
        df = df.set_index('交易日期')
        df = df.rename(columns={price_col_name: 'Price', thermometer_col_name: 'Thermometer'})
        return df[['Price', 'Thermometer']].dropna()
    except Exception as e:
        st.error(f"加载文件时发生错误: {e}")
        return None

@st.cache_data(ttl=3600)
def load_yfinance_data(ticker):
    """(备用功能) 加载yfinance数据，并创建一个简单的占位温度计。"""
    st.info("yfinance数据没有预设温度计，将使用252日滚动价格分位数作为占位指标。")
    data = yf.download(ticker, period="max")
    if data.empty:
        st.error(f"无法加载 {ticker} 的yfinance数据。")
        return None
    data['Price'] = data['Close']
    data['Thermometer'] = data['Price'].rolling(252, min_periods=100).rank(pct=True) * 100
    return data[['Price', 'Thermometer']].dropna()

def get_data_hub(data_source_choice, uploaded_file, yfinance_ticker, index_name):
    """数据中心，根据用户选择加载相应的数据，并统一格式。"""
    if data_source_choice == '本地文件上传':
        if uploaded_file:
            return load_excel_data(uploaded_file, index_name)
        else:
            st.warning("请上传一个Excel文件以使用此选项。")
            return None
    elif data_source_choice == '其他 (yfinance)':
        return load_yfinance_data(yfinance_ticker)
    else:
        st.error("无效的数据源选择。")
        return None

# --- 计算与回测模块 ---
def calculate_trend(df, trend_type, trend_window, ma_window):
    """计算趋势指标 (使用温度计指标进行计算) """
    df_trend = df.copy()
    df_trend['Uptrend'] = False
    if trend_type == '历史窗口比较':
        df_trend['Thermometer_Prior'] = df_trend['Thermometer'].shift(trend_window)
        df_trend['Uptrend'] = df_trend['Thermometer'] > df_trend['Thermometer_Prior']
    elif trend_type == '移动平均线':
        df_trend['MA_Thermometer'] = df_trend['Thermometer'].rolling(window=ma_window).mean()
        df_trend['Uptrend'] = df_trend['Thermometer'] > df_trend['MA_Thermometer']
    return df_trend.dropna()

def calculate_alpha_beta(returns_strategy, returns_benchmark):
    """计算Alpha和Beta"""
    common_index = returns_strategy.index.intersection(returns_benchmark.index)
    returns_strategy = returns_strategy.loc[common_index]
    returns_benchmark = returns_benchmark.loc[common_index]

    if len(common_index) < 2:
        return np.nan, np.nan

    X = sm.add_constant(returns_benchmark)
    model = sm.OLS(returns_strategy, X, missing='drop').fit()
    beta = model.params.iloc[1]
    alpha = model.params.iloc[0] * 252
    return alpha, beta

def run_backtest(df, params):
    """执行回测并生成交易列表，修正为T+1日交易，现在接受一个参数字典"""
    df_backtest = df.copy()
    df_backtest['Signal'] = 0
    
    buy_threshold = params['buy_threshold']
    sell_threshold = params['sell_threshold']
    holding_periods = params['holding_periods']
    filter_consecutive_signals = params['filter_consecutive_signals']
    low_buy_downtrend = params['low_buy_downtrend']
    low_sell_uptrend = params['low_sell_uptrend']
    mid_buy_uptrend = params['mid_buy_uptrend']
    mid_sell_downtrend = params['mid_sell_downtrend']
    high_buy_downtrend = params['high_buy_downtrend']
    high_sell_uptrend = params['high_sell_uptrend']

    buy_signals = pd.Series(False, index=df_backtest.index)
    sell_signals = pd.Series(False, index=df_backtest.index)
    
    if 'Uptrend' in df_backtest.columns and params['use_trend_as_filter']:
        uptrend = df_backtest['Uptrend']
        downtrend = ~uptrend

        low_zone = df_backtest['Thermometer'] < buy_threshold
        if low_buy_downtrend:
            buy_signals |= low_zone & downtrend
        if low_sell_uptrend:
            sell_signals |= low_zone & uptrend
        
        mid_zone = (df_backtest['Thermometer'] >= buy_threshold) & (df_backtest['Thermometer'] <= sell_threshold)
        if mid_buy_uptrend:
            buy_signals |= mid_zone & uptrend
        if mid_sell_downtrend:
            sell_signals |= mid_zone & downtrend
        
        high_zone = df_backtest['Thermometer'] > sell_threshold
        if high_buy_downtrend:
            buy_signals |= high_zone & downtrend
        if high_sell_uptrend:
            sell_signals |= high_zone & uptrend
    else:
        buy_signals = df_backtest['Thermometer'] < buy_threshold
        sell_signals = df_backtest['Thermometer'] > sell_threshold
    
    df_backtest.loc[buy_signals, 'Signal'] = 1
    df_backtest.loc[sell_signals, 'Signal'] = -1
    
    if filter_consecutive_signals:
        signals = df_backtest[df_backtest['Signal'] != 0]['Signal']
        signals_cleaned = signals[signals != signals.shift(1)]
    else:
        signals_cleaned = df_backtest[df_backtest['Signal'] != 0]['Signal']

    trades = []
    all_daily_returns = {y: pd.Series(dtype='float64') for y in holding_periods}

    for date, signal in signals_cleaned.items():
        if signal == 1:
            buy_date_actual_series = df_backtest.index[df_backtest.index > date]
            if not buy_date_actual_series.empty:
                buy_date_actual = buy_date_actual_series[0]
            else:
                continue
            
            buy_price = df_backtest.loc[buy_date_actual, 'Price']
            trade_results = {'Signal_Date': date, 'Buy_Date': buy_date_actual, 'Buy_Price': buy_price, 'Thermometer_at_Signal': df_backtest.loc[date, 'Thermometer']}
            
            for hold_y in holding_periods:
                sell_date_target = buy_date_actual + timedelta(days=hold_y * 365.25)
                future_prices = df_backtest.loc[buy_date_actual:].iloc[1:]
                sell_date_actual_series = future_prices.index[future_prices.index >= sell_date_target]
                
                if not sell_date_actual_series.empty:
                    sell_date_actual = sell_date_actual_series[0]
                    sell_price = df_backtest.loc[sell_date_actual, 'Price']
                    trade_results[f'Return_{hold_y}Y'] = (sell_price / buy_price - 1) * 100
                    daily_returns = df_backtest.loc[buy_date_actual:sell_date_actual, 'Price'].pct_change().dropna()
                    all_daily_returns[hold_y] = pd.concat([all_daily_returns[hold_y], daily_returns])
                else:
                    trade_results[f'Return_{hold_y}Y'] = np.nan
            trades.append(trade_results)

    for y in holding_periods:
        if not all_daily_returns[y].empty:
            all_daily_returns[y] = all_daily_returns[y].loc[~all_daily_returns[y].index.duplicated(keep='first')]

    return pd.DataFrame(trades), df_backtest, all_daily_returns, df_backtest['Price'].pct_change().dropna()

def calculate_performance_metrics(trades_df, holding_periods, daily_returns_strategy, benchmark_returns):
    """计算各项性能指标"""
    if trades_df.empty:
        return {y: {'success_rate': 0, 'avg_return': 0, 'annualized_return': 0, 'total_trades': 0, 'alpha': np.nan, 'beta': np.nan} for y in holding_periods}

    metrics = {}
    for y in holding_periods:
        col_name = f'Return_{y}Y'
        valid_trades = trades_df[col_name].dropna()
        if valid_trades.empty:
            metrics[y] = {'success_rate': 0, 'avg_return': 0, 'annualized_return': 0, 'total_trades': 0, 'alpha': np.nan, 'beta': np.nan}
            continue

        success_rate = (valid_trades > 0).sum() / len(valid_trades) * 100 if len(valid_trades) > 0 else 0
        avg_return = valid_trades.mean()
        annualized_return = ((1 + avg_return / 100) ** (1/y) - 1) * 100 if y > 0 else avg_return
        
        alpha, beta = calculate_alpha_beta(daily_returns_strategy[y], benchmark_returns)
        
        metrics[y] = {
            'success_rate': success_rate,
            'avg_return': avg_return,
            'annualized_return': annualized_return,
            'total_trades': len(valid_trades),
            'alpha': alpha,
            'beta': beta
        }
    return metrics

def plot_compare_results(df_plot, trades_df_1, trades_df_2, show_signals_1, show_signals_2, buy_threshold_1, sell_threshold_1, buy_threshold_2, sell_threshold_2, index_name):
    """
    使用Plotly绘制高度交互的结果图，对比两个策略的信号。
    已修改：指数价格的Y轴范围将根据指数类型动态调整。
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # 根据指数名称动态设置Y轴范围
    if index_name == '300':
        y_range = [2500, 6000]
    elif index_name == '500':
        y_range = [4000, 8000]
    elif index_name == '1000':
        y_range = [5400, 7200]
    else:
        # 如果是yfinance或其他未知指数，则让plotly自动调整
        y_range = None

    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['Price'], mode='lines',
                             line=dict(color='#3498DB', width=2.5),
                             name='指数价格',
                             legendgroup='price',
                             showlegend=True), secondary_y=False)

    if 'Uptrend' in df_plot.columns:
        df_plot['trend_group'] = (df_plot['Uptrend'] != df_plot['Uptrend'].shift()).cumsum()
        unique_groups = df_plot['trend_group'].unique()
        for i, group_id in enumerate(unique_groups):
            group = df_plot[df_plot['trend_group'] == group_id]
            is_uptrend = group['Uptrend'].iloc[0]
            color = '#E74C3C' if is_uptrend else '#2ECC71'
            name = '温度计 (上行趋势)' if is_uptrend else '温度计 (下行趋势)'
            show_legend = (i == 0) or (i == 1)
            fig.add_trace(go.Scatter(x=group.index, y=group['Thermometer'], mode='lines',
                                     line=dict(color=color, width=1.5, dash='dot'),
                                     name=name,
                                     legendgroup='thermometer',
                                     showlegend=show_legend), secondary_y=True)
    else:
        fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot['Thermometer'], mode='lines',
                                 line=dict(color='rgba(243, 156, 18, 0.7)', dash='dot', width=1.5),
                                 name='温度计',
                                 legendgroup='thermometer'), secondary_y=True)
    
    if show_signals_1 and not trades_df_1.empty and 'Buy_Price' in trades_df_1.columns:
        buy_trades_1 = trades_df_1[trades_df_1['Buy_Price'].notna()]
        fig.add_trace(go.Scatter(x=buy_trades_1['Buy_Date'], y=buy_trades_1['Buy_Price'], mode='markers',
                                 marker=dict(symbol='triangle-up', color='blue', size=12, line=dict(width=1, color='black')),
                                 name='策略 1 买入',
                                 hoverinfo='x+y+text',
                                 hovertext=[f"信号日期: {s_date.strftime('%Y-%m-%d')}<br>温度计: {t:.1f}" for s_date, t in zip(buy_trades_1['Signal_Date'], buy_trades_1['Thermometer_at_Signal'])]), 
                                 secondary_y=False)

    if show_signals_2 and not trades_df_2.empty and 'Buy_Price' in trades_df_2.columns:
        buy_trades_2 = trades_df_2[trades_df_2['Buy_Price'].notna()]
        fig.add_trace(go.Scatter(x=buy_trades_2['Buy_Date'], y=buy_trades_2['Buy_Price'], mode='markers',
                                 marker=dict(symbol='circle', color='red', size=12, line=dict(width=1, color='black')),
                                 name='策略 2 买入',
                                 hoverinfo='x+y+text',
                                 hovertext=[f"信号日期: {s_date.strftime('%Y-%m-%d')}<br>温度计: {t:.1f}" for s_date, t in zip(buy_trades_2['Signal_Date'], buy_trades_2['Thermometer_at_Signal'])]), 
                                 secondary_y=False)

    fig.add_hrect(y0=0, y1=buy_threshold_1, fillcolor="blue", opacity=0.05, line_width=0, secondary_y=True)
    fig.add_hrect(y0=sell_threshold_1, y1=100, fillcolor="blue", opacity=0.05, line_width=0, secondary_y=True)
    fig.add_hrect(y0=0, y1=buy_threshold_2, fillcolor="red", opacity=0.05, line_width=0, secondary_y=True)
    fig.add_hrect(y0=sell_threshold_2, y1=100, fillcolor="red", opacity=0.05, line_width=0, secondary_y=True)
    
    fig.update_layout(
        title_text='<b>策略表现对比可视化图表</b>',
        xaxis_title='日期',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=True,
        template="plotly_white",
        dragmode='pan'
    )
    
    # 动态设置指数价格的Y轴范围
    fig.update_yaxes(title_text="<b>指数价格</b>", secondary_y=False, gridcolor='lightgrey', range=y_range)
    # 温度计的Y轴范围保持固定
    fig.update_yaxes(title_text="<b>温度计 (0-100)</b>", secondary_y=True, range=[0, 100], showgrid=False)
    
    return fig

# --- 参数配置函数 (修改后) ---
def get_strategy_params(col, strategy_name, expanded=True, default_buy=30, default_sell=70):
    """一个用于获取策略参数的封装函数，现在接收一个列对象。"""
    with col.expander(f'⚙️ **{strategy_name} 参数配置**', expanded=expanded):
        st.markdown("---")
        index_choice = st.selectbox(f'选择数据来源', ('本地文件上传', '其他 (yfinance)'), key=f'{strategy_name}_index')
        yfinance_ticker = ''
        if index_choice == '其他 (yfinance)':
            yfinance_ticker = st.text_input('输入yfinance代码', value='^GSPC', key=f'{strategy_name}_yfinance')
        
        index_name = ''
        if index_choice == '本地文件上传':
            index_name = st.selectbox(f'选择本地回测指数', ('300', '500', '1000'), key=f'{strategy_name}_local_index')
            st.info(f"请确保您的Excel文件包含 '交易日期'、'{index_name}指数点位' 和 '{index_name}指数温度计' 等列。")

        st.markdown("---")
        use_trend_as_filter = st.checkbox('启用趋势分析', value=True, key=f'{strategy_name}_use_trend')
        filter_consecutive_signals = st.checkbox('过滤连续信号', value=True, key=f'{strategy_name}_filter_consecutive')
        
        buy_threshold = st.slider('买入温度阈值 (低位)', 0, 100, default_buy, key=f'{strategy_name}_buy_threshold')
        sell_threshold = st.slider('卖出温度阈值 (高位)', 0, 100, default_sell, key=f'{strategy_name}_sell_threshold')
        holding_periods = st.multiselect('选择回测持有期 (年)', options=[1, 2, 3, 5], default=[1, 2, 3], key=f'{strategy_name}_holding_periods')

        trend_indicator_type, trend_window, ma_window = None, None, None
        low_buy_downtrend, low_sell_uptrend = True, False
        mid_buy_uptrend, mid_sell_downtrend = False, False
        high_buy_downtrend, high_sell_uptrend = False, True
        
        if use_trend_as_filter:
            st.markdown('---')
            st.subheader('定义趋势')
            trend_indicator_type = st.radio('选择趋势指标类型', ('移动平均线', '历史窗口比较'), key=f'{strategy_name}_trend_type')
            if trend_indicator_type == '历史窗口比较':
                trend_window = st.number_input('历史比较窗口 (交易日)', min_value=30, max_value=1000, value=252, key=f'{strategy_name}_trend_window')
            else:
                ma_window = st.number_input('移动平均线窗口 (交易日)', min_value=20, max_value=300, value=200, key=f'{strategy_name}_ma_window')

            st.markdown('---')
            st.subheader(f'策略组合 ({buy_threshold}-{sell_threshold}区间)')
            st.info("请选择在不同温度区间的交易逻辑。")

            col_low, col_mid, col_high = st.columns(3)
            with col_low:
                st.caption('低于买入阈值')
                low_buy_downtrend = st.checkbox(f'向下趋势时买入 (超跌)', value=True, key=f'{strategy_name}_low_buy_downtrend')
                low_sell_uptrend = st.checkbox(f'向上趋势时卖出 (反弹止盈)', value=False, key=f'{strategy_name}_low_sell_uptrend')
            with col_mid:
                st.caption('中间区间')
                mid_buy_uptrend = st.checkbox(f'向上趋势时买入 (追涨)', value=False, key=f'{strategy_name}_mid_buy_uptrend')
                mid_sell_downtrend = st.checkbox(f'向下趋势时卖出 (止损)', value=False, key=f'{strategy_name}_mid_sell_downtrend')
            with col_high:
                st.caption('高于卖出阈值')
                high_buy_downtrend = st.checkbox(f'向下趋势时买入 (高位补仓)', value=False, key=f'{strategy_name}_high_buy_downtrend')
                high_sell_uptrend = st.checkbox(f'向上趋势时卖出 (高位止盈)', value=True, key=f'{strategy_name}_high_sell_uptrend')

    return {
        'index_choice': index_choice,
        'yfinance_ticker': yfinance_ticker,
        'index_name': index_name,
        'use_trend_as_filter': use_trend_as_filter,
        'filter_consecutive_signals': filter_consecutive_signals,
        'buy_threshold': buy_threshold,
        'sell_threshold': sell_threshold,
        'holding_periods': holding_periods,
        'trend_indicator_type': trend_indicator_type,
        'trend_window': trend_window,
        'ma_window': ma_window,
        'low_buy_downtrend': low_buy_downtrend,
        'low_sell_uptrend': low_sell_uptrend,
        'mid_buy_uptrend': mid_buy_uptrend,
        'mid_sell_downtrend': mid_sell_downtrend,
        'high_buy_downtrend': high_buy_downtrend,
        'high_sell_uptrend': high_sell_uptrend,
    }

# ====================================================================
# --- Streamlit UI 主体内容 (修改后) ---
# ====================================================================
st.title('📈 市场温度计与趋势策略回测平台')
st.markdown("---")
st.subheader('数据上传')
uploaded_file = st.file_uploader("请在此处上传您的回测数据文件 (Excel格式)", type=['xlsx'])
st.info("文件需要包含 '交易日期'、'指数点位' 和 '指数温度计' 等列。具体名称请在下方策略配置中选择指数后查看提示。")

st.markdown("---")
st.subheader('策略回测配置')
st.markdown("请在下方配置两个不同的策略参数，然后点击“开始回测”按钮查看对比结果。")

col1, col2 = st.columns(2)
params_1 = get_strategy_params(col1, '策略 1', expanded=True)
params_2 = get_strategy_params(col2, '策略 2', expanded=True, default_buy=20, default_sell=80)

# --- 回测操作区 ---
st.markdown('---')
st.subheader('回测控制台')
col_btn, col_chk_1, col_chk_2 = st.columns([1, 1, 1])
with col_btn:
    run_button = st.button('🚀 开始回测', use_container_width=True)
with col_chk_1:
    show_signals_on_plot_1 = st.checkbox('显示策略 1 交易信号', value=True)
with col_chk_2:
    show_signals_on_plot_2 = st.checkbox('显示策略 2 交易信号', value=True)

# --- 结果展示区 ---
if run_button:
    with st.spinner('正在加载数据并执行回测...'):
        # 确保两个策略选择的是同一个指数进行回测
        if params_1['index_name'] != params_2['index_name'] and params_1['index_choice'] == '本地文件上传' and params_2['index_choice'] == '本地文件上传':
            st.error("为进行公平对比，两个本地策略必须选择相同的回测指数。请调整您的选择。")
        else:
            raw_data = get_data_hub(params_1['index_choice'], uploaded_file, params_1['yfinance_ticker'], params_1['index_name'])

            if raw_data is not None and not raw_data.empty and params_1['holding_periods']:
                
                # --- 策略 1 回测 ---
                if params_1['use_trend_as_filter']:
                    df_with_trend_1 = calculate_trend(raw_data, params_1['trend_indicator_type'], params_1['trend_window'], params_1['ma_window'])
                else:
                    df_with_trend_1 = raw_data
                trades_df_1, df_final_1, daily_returns_1, benchmark_returns_1 = run_backtest(df_with_trend_1, params_1)
                performance_metrics_1 = calculate_performance_metrics(trades_df_1, params_1['holding_periods'], daily_returns_1, benchmark_returns_1)
                
                # --- 策略 2 回测 ---
                if params_2['use_trend_as_filter']:
                    df_with_trend_2 = calculate_trend(raw_data, params_2['trend_indicator_type'], params_2['trend_window'], params_2['ma_window'])
                else:
                    df_with_trend_2 = raw_data
                trades_df_2, df_final_2, daily_returns_2, benchmark_returns_2 = run_backtest(df_with_trend_2, params_2)
                performance_metrics_2 = calculate_performance_metrics(trades_df_2, params_2['holding_periods'], daily_returns_2, benchmark_returns_2)

                st.success('回测完成！')
                
                st.header("📈 策略表现对比可视化图表")
                st.plotly_chart(plot_compare_results(
                    df_final_1, trades_df_1, trades_df_2, 
                    show_signals_on_plot_1, show_signals_on_plot_2,
                    params_1['buy_threshold'], params_1['sell_threshold'],
                    params_2['buy_threshold'], params_2['sell_threshold'],
                    params_1['index_name']),
                    use_container_width=True
                )

                tab1, tab2, tab3, tab4 = st.tabs(["📊 结果对比", "📜 策略 1 交易列表", "📜 策略 2 交易列表", "📋 详细数据"])

                with tab1:
                    st.header('核心表现指标对比')
                    # 这里使用params_1的持有期作为基准，因为应该是一样的
                    for y in params_1['holding_periods']:
                        st.subheader(f'持有 {y} 年策略表现对比')
                        metrics_1 = performance_metrics_1.get(y, {})
                        metrics_2 = performance_metrics_2.get(y, {})

                        df_metrics = pd.DataFrame({
                            '指标': ['总交易次数', '成功率', '平均单次收益', '年化收益率', 'Alpha (年化)', 'Beta'],
                            '策略 1': [
                                metrics_1.get('total_trades', np.nan),
                                f"{metrics_1.get('success_rate', np.nan):.2f}%",
                                f"{metrics_1.get('avg_return', np.nan):.2f}%",
                                f"{metrics_1.get('annualized_return', np.nan):.2f}%",
                                f"{metrics_1.get('alpha', np.nan):.2f}",
                                f"{metrics_1.get('beta', np.nan):.2f}"
                            ],
                            '策略 2': [
                                metrics_2.get('total_trades', np.nan),
                                f"{metrics_2.get('success_rate', np.nan):.2f}%",
                                f"{metrics_2.get('avg_return', np.nan):.2f}%",
                                f"{metrics_2.get('annualized_return', np.nan):.2f}%",
                                f"{metrics_2.get('alpha', np.nan):.2f}",
                                f"{metrics_2.get('beta', np.nan):.2f}"
                            ]
                        })
                        st.dataframe(df_metrics.style.set_properties(**{'font-size': '1.4em'}), hide_index=True, use_container_width=True)

                with tab2:
                    st.header('策略 1 交易信号列表')
                    st.dataframe(trades_df_1.style.format({col: '{:.2f}' for col in trades_df_1.columns if 'Return' in col or 'Price' in col or 'Thermometer' in col}).set_properties(**{'font-size': '1.2em'}), use_container_width=True)

                with tab3:
                    st.header('策略 2 交易信号列表')
                    st.dataframe(trades_df_2.style.format({col: '{:.2f}' for col in trades_df_2.columns if 'Return' in col or 'Price' in col or 'Thermometer' in col}).set_properties(**{'font-size': '1.2em'}), use_container_width=True)
                
                with tab4:
                    st.header('回测明细数据')
                    st.info("展示策略1的回测数据，因为通常两个策略基于同一基础数据")
                    st.dataframe(df_final_1.style.set_properties(**{'font-size': '1.2em'}), use_container_width=True)
            else:
                st.error("数据加载失败或参数未正确设置，无法开始回测。")
else:
    st.info('请在上方上传数据，配置策略参数，然后点击“开始回测”按钮。')
