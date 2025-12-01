
# Capstone Project Presentation: Frontend UI/UX

## I. High-Level Overview

This document provides a comprehensive overview of the frontend architecture and UI/UX features for the AI-Powered Product Recommendation System. The frontend is a modern, responsive, and interactive single-page application (SPA) built with React.

### A. Core Technologies

*   **React (v19.1.1):** The core of our application is built using the latest version of React, leveraging its component-based architecture for building a modular and maintainable UI. We've used Hooks extensively for state management and side effects.
*   **Vite (v7.1.7):** We are using Vite as our build tool and development server. Its fast refresh and optimized build process have significantly improved our development workflow.
*   **React Router (v7.9.5):** For client-side routing, we've implemented React Router to create a seamless navigation experience between different pages like "Home", "About", and "Features".
*   **Tailwind CSS (v4.1.13):** The entire UI is styled using Tailwind CSS, a utility-first CSS framework that has allowed us to rapidly build a custom and responsive design. We have a centralized theme configuration in `tailwind.config.js`.
*   **Lucide React:** For icons, we've used Lucide React, a lightweight and modern icon library that provides a consistent and clean look and feel across the application.
*   **GSAP (GreenSock Animation Platform):** To create a rich and engaging user experience, we've used GSAP for some of the more complex animations, such as the interactive background and the animated text on the hero section.

### B. Frontend Architecture

The frontend is structured in a logical and scalable way:

*   **`src/components`:** This directory contains all our reusable UI components, from simple buttons to complex modals.
*   **`src/pages`:**  Each page in our application has its own component in this directory.
*   **`src/context`:** We use React's Context API for managing global state, such as the theme (dark/light mode) and the product comparison list.
*   **`src/hooks`:** Custom hooks are used to encapsulate and reuse stateful logic, such as managing search history and recently viewed products.
*   **`src/services`:** This directory contains the logic for interacting with external APIs, including our backend for product recommendations and the speech-to-text service.

---

## II. Core UI/UX Features

Here is a detailed breakdown of the key UI/UX features you have implemented.

### 1. AI-Powered Search & Interactive Hero Section

*   **Description:** The main feature of the application is the AI-powered search bar. Users can type in natural language queries to find products. The hero section is designed to be engaging and immediately communicate the app's purpose.
*   **Implementation Details:**
    *   **Component:** `ProductRecommendationApp.jsx`
    *   **State Management:** The `prompt` state is managed using `useState`.
    *   **API Interaction:** The `handleSubmit` function sends the user's query to the backend API.
    *   **UI/UX:**
        *   The search bar has a clean, modern design and is the central focus of the homepage.
        *   The hero section features an animated title ("AI-Powered Product Discovery") that types itself out, created using `useState` and `setInterval`.
        *   An interactive background with animated blobs and particles is created using CSS animations and GSAP.
        *   Example prompts are provided to guide the user.
*   **Talking Points:**
    > "The heart of our application is the AI-powered search. I've designed the UI to be clean and intuitive, with the search bar as the main focal point. The hero section features an animated title and an interactive background to create an engaging first impression. The goal was to make the search experience feel modern and intelligent, right from the start."

### 2. Voice Search

*   **Description:** To enhance accessibility and provide a modern user experience, we've implemented a voice search feature. Users can click the microphone icon to speak their query.
*   **Implementation Details:**
    *   **Component:** `ProductRecommendationApp.jsx`
    *   **Service:** `src/services/speechToTextService.js` which uses the browser's built-in Web Speech API (`SpeechRecognition`).
    *   **UI/UX:**
        *   A microphone icon is placed next to the search bar.
        *   The UI provides clear feedback to the user during the recording and processing states.
        *   Error handling is implemented to inform the user if microphone access is denied or if the browser doesn't support the API.
*   **Talking Points:**
    > "To make our application more accessible and convenient, I've integrated a voice search feature. This allows users to simply speak their search query. I've used the Web Speech API for this, and the UI provides real-time feedback to the user, indicating when the app is listening and processing their speech. This creates a more natural and hands-free search experience."

### 3. Product Comparison

*   **Description:** Users can select multiple products to compare them side-by-side in a detailed modal view.
*   **Implementation Details:**
    *   **Components:** `ComparisonButton.jsx`, `ProductComparisonModal.jsx`
    *   **Context:** `src/context/ComparisonContext.jsx` is used to manage the list of products to be compared. This allows any component in the app to add a product to the comparison list.
    *   **UI/UX:**
        *   A "Compare" button is available on each product card.
        *   The UI provides feedback when a product is added to the comparison list.
        *   The `ProductComparisonModal` displays a detailed, side-by-side comparison of the selected products, including their specifications and sentiment analysis scores.
*   **Talking Points:**
    > "One of the key features I've implemented is the product comparison tool. Users can select products they're interested in, and then view a detailed, side-by-side comparison. I've used React's Context API to manage the state of the comparison list, which makes it easy to add products from anywhere in the app. The comparison modal is designed to present a lot of information in a clear and easy-to-understand format."

### 4. Aspect-Based Filtering & Sentiment Analysis

*   **Description:** After a search, users can filter the results based on specific product aspects (e.g., "battery life", "display"). The application then displays sentiment scores for these aspects.
*   **Implementation Details:**
    *   **Components:** `AspectFilterModal.jsx`, `SentimentBadge.jsx`, `ReviewAnalysisDetails.jsx`
    *   **Service:** `src/services/aspectSentimentService.js`
    *   **UI/UX:**
        *   The `AspectFilterModal` allows users to select the aspects they care about.
        *   `SentimentBadge` components are used to visually represent the sentiment (positive, negative, neutral) for each aspect.
        *   The `ReviewAnalysisDetails` component provides a more in-depth look at the sentiment analysis, showing the reviews that contributed to the score.
*   **Talking Points:**
    > "A core part of our project is Aspect-Based Sentiment Analysis, and I was responsible for designing the UI to present this complex data to the user in a simple way. After a search, users can filter products by aspects like 'battery' or 'display'. The results are then enriched with sentiment scores, which are visualized using color-coded badges. Users can even drill down to see the specific reviews that influenced the sentiment score. This provides a much deeper insight than a simple star rating."

### 5. Product Details Modal

*   **Description:** Users can click on a product to view its full details in a modal window, without leaving the search results page.
*   **Implementation Details:**
    *   **Component:** `ProductDetailsModal.jsx`
    *   **State Management:** The `selectedProductForModal` and `isModalOpen` states are managed in `ProductRecommendationApp.jsx`.
    *   **UI/UX:**
        *   The modal provides a comprehensive view of the product, including its name, image, price, specifications, and reviews.
        *   The modal is designed to be responsive and easy to navigate.
        *   It includes features like adding to favorites, adding to comparison, and sharing.
*   **Talking Points:**
    > "To provide a seamless browsing experience, I've implemented a product details modal. This allows users to view all the details of a product without navigating away from the search results. The modal is designed to be a one-stop-shop for all product information, including specifications, pricing, and our unique sentiment analysis data. It's fully responsive and includes actions like adding to favorites or comparing."

### 6. Dark/Light Theme

*   **Description:** The application supports both dark and light themes, allowing users to choose their preferred viewing mode.
*   **Implementation Details:**
    *   **Component:** `ThemeToggle.jsx`
    *   **Context:** `src/context/ThemeContext.jsx` provides the current theme to all components in the application.
    *   **Styling:** Tailwind CSS's dark mode variant is used to apply different styles for the dark and light themes. The `isDark` class is applied to the root element.
*   **Talking Points:**
    > "To improve user comfort and accessibility, I've implemented a dark/light theme toggle. I used React's Context API to manage the theme state globally, and Tailwind CSS's dark mode features to apply the styling. This allows the user to switch between themes seamlessly, and their preference is saved for future visits."

### 7. Search History & Recently Viewed

*   **Description:** The application keeps track of the user's search history and recently viewed products.
*   **Implementation Details:**
    *   **Hooks:** `useSearchHistory.js` and `useRecentlyViewed.js` are custom hooks that encapsulate the logic for storing and retrieving this data from the browser's `localStorage`.
    *   **Components:** `RecentlyViewedPanel.jsx`
    *   **UI/UX:**
        *   Search history is displayed as a dropdown below the search bar.
        *   Recently viewed products are shown in a dedicated panel, allowing users to quickly go back to products they've looked at.
*   **Talking Points:**
    > "To enhance the user's journey, I've implemented features for tracking search history and recently viewed products. I created custom React hooks to manage this data using `localStorage`, which means the user's history is preserved between sessions. This makes it easy for users to pick up where they left off and revisit products they're interested in."

---

## III. Demonstration Flow

Here is a suggested flow for your presentation:

1.  **Start on the homepage.** Talk about the overall design, the interactive hero section, and the AI-powered search bar.
2.  **Perform a search.** Use a natural language query like "laptops with great battery life".
3.  **Show the search results.** Point out the product cards, the sentiment badges, and the overall layout.
4.  **Use the Aspect Filter.** Open the aspect filter modal and add another aspect, like "display". Show how the results are updated and re-ranked based on the new criteria.
5.  **Open the Product Details Modal.** Click on a product to show the detailed view. Explain the different sections of the modal.
6.  **Use the Product Comparison.** Add a few products to the comparison list and then open the comparison modal. Explain the side-by-side view.
7.  **Demonstrate Voice Search.** Go back to the homepage and use the voice search to perform a new search.
8.  **Show the Theme Toggle.** Switch between the light and dark themes to showcase the design.
9.  **Show Search History and Recently Viewed.** Demonstrate how the application remembers the user's activity.
10. **Briefly touch on the 'About' and 'Features' pages** to show the routing and static content capabilities.

Good luck with your presentation!
